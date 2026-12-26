"""Tests for the TFLite detection model shared by the TFLite detectors."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers

from frigate.detectors.detector_config import ModelConfig, ModelTypeEnum
from frigate.detectors.detector_utils import (
    Interpreter,
    TFLiteDetectionModel,
    raise_ssd_score_threshold,
)
from frigate.detectors.plugins.edgetpu_tfl import EdgeTpuTfl


class FakeInterpreter:
    """Stands in for a TFLite interpreter with fixed output tensors."""

    def __init__(self, outputs, input_dtype=np.uint8, allocate_error=None):
        self.outputs = {}
        self.output_details = []
        self.allocate_error = allocate_error
        self.input_details = [
            {"index": 0, "dtype": input_dtype, "shape": np.array([1, 320, 320, 3])}
        ]
        self.input = None

        for i, (tensor, quantization) in enumerate(outputs, start=1):
            self.outputs[i] = tensor
            self.output_details.append(
                {
                    "index": i,
                    "dtype": tensor.dtype,
                    "shape": np.array(tensor.shape),
                    "quantization": quantization,
                }
            )

    def allocate_tensors(self):
        if self.allocate_error:
            raise self.allocate_error

    def get_input_details(self):
        return self.input_details

    def get_output_details(self):
        return self.output_details

    def set_tensor(self, index, value):
        self.input = value

    def invoke(self):
        pass

    def tensor(self, index):
        return lambda: self.outputs[index]

    def get_tensor(self, index):
        return self.outputs[index]


def model_with_type(model_type) -> ModelConfig:
    return ModelConfig(
        path="/config/model.tflite",
        model_type=model_type,
        labelmap_path=None,
        labelmap={0: "person"},
        width=320,
        height=320,
    )


def ssd_outputs(scores, count=None):
    num = len(scores)
    boxes = np.tile(np.array([0.1, 0.2, 0.3, 0.4], np.float32), (1, num, 1))
    class_ids = np.arange(num, dtype=np.float32).reshape(1, num)
    scores = np.array(scores, np.float32).reshape(1, num)
    count = np.array([num if count is None else count], np.float32)
    return [
        (boxes, (0.0, 0)),
        (class_ids, (0.0, 0)),
        (scores, (0.0, 0)),
        (count, (0.0, 0)),
    ]


# 320x320 YOLO heads at strides 8, 16 and 32 have 40*40 + 20*20 + 10*10 anchors
YOLO_ANCHORS = 2100
YOLO_CLASSES = 3
SCORES_SCALE = 1 / 32
BOXES_SCALE = 0.1


def yolo_outputs(candidates, dtype=np.int8):
    """Build quantized YOLO outputs.

    Args:
        candidates: (anchor index, class id, logit, ltrb distances in strides)
        dtype: The output tensors' type

    Returns:
        The class score and DFL box tensors with their quantization
    """
    scores = np.full((1, YOLO_ANCHORS, YOLO_CLASSES), -128, dtype)
    boxes = np.full((1, YOLO_ANCHORS, 4, 16), -100, dtype)

    for anchor, class_id, logit, distances in candidates:
        scores[0, anchor, class_id] = round(logit / SCORES_SCALE)

        # a single hot bin per side decodes to that bin's distance
        for side, distance in enumerate(distances):
            boxes[0, anchor, side, distance] = 100

    boxes = boxes.reshape(1, YOLO_ANCHORS, 64)

    if np.issubdtype(dtype, np.floating):
        return [(scores, (0.0, 0)), (boxes, (0.0, 0))]

    return [(scores, (SCORES_SCALE, 0)), (boxes, (BOXES_SCALE, 0))]


class TestTFLiteDetectionModel(unittest.TestCase):
    def test_ssd_returns_detections_above_min_score(self):
        interpreter = FakeInterpreter(ssd_outputs([0.9, 0.5, 0.3, 0.8]))
        model = TFLiteDetectionModel(
            interpreter, model_with_type(ModelTypeEnum.ssd), "cpu"
        )

        detections = model.detect_raw(np.zeros((1, 320, 320, 3), np.uint8))

        # stops at the first score under the minimum, as SSD scores are sorted
        np.testing.assert_allclose(
            detections[:2],
            [[0, 0.9, 0.1, 0.2, 0.3, 0.4], [1, 0.5, 0.1, 0.2, 0.3, 0.4]],
            rtol=1e-6,
        )
        self.assertFalse(detections[2:].any())

    def test_ssd_caps_detections_at_twenty(self):
        interpreter = FakeInterpreter(ssd_outputs([0.9] * 25))
        model = TFLiteDetectionModel(
            interpreter, model_with_type(ModelTypeEnum.ssd), "cpu"
        )

        detections = model.detect_raw(np.zeros((1, 320, 320, 3), np.uint8))

        self.assertEqual(detections.shape, (20, 6))
        self.assertTrue((detections[:, 1] == np.float32(0.9)).all())

    def test_ssd_model_without_four_outputs_is_rejected(self):
        interpreter = FakeInterpreter(yolo_outputs([]))

        with self.assertRaisesRegex(ValueError, "yolo-generic"):
            TFLiteDetectionModel(interpreter, model_with_type(ModelTypeEnum.ssd), "cpu")

    def test_int8_input_is_shifted_from_uint8(self):
        interpreter = FakeInterpreter(ssd_outputs([0.9], count=0), np.int8)
        model = TFLiteDetectionModel(
            interpreter, model_with_type(ModelTypeEnum.ssd), "cpu"
        )
        frame = np.zeros((1, 320, 320, 3), np.uint8)
        frame[0, 0, 0] = [0, 128, 255]

        model.detect_raw(frame)

        self.assertEqual(interpreter.input.dtype, np.int8)
        self.assertEqual(interpreter.input[0, 0, 0].tolist(), [-128, 0, 127])

    def test_yolo_decodes_quantized_outputs(self):
        # anchor 420 is row 10, column 20 of the stride 8 head, centered on
        # (20.5, 10.5) strides. Its neighbor overlaps it and should be removed
        # by NMS as it has a lower score.
        interpreter = FakeInterpreter(
            yolo_outputs([(420, 2, 2.0, (2, 3, 4, 5)), (421, 1, 1.0, (2, 3, 4, 5))])
        )
        model = TFLiteDetectionModel(
            interpreter, model_with_type(ModelTypeEnum.yologeneric), "cpu"
        )

        detections = model.detect_raw(np.zeros((1, 320, 320, 3), np.uint8))

        # box corners are (20.5 - 2, 10.5 - 3) and (20.5 + 4, 10.5 + 5) strides
        np.testing.assert_allclose(
            detections[0],
            [2, 1 / (1 + np.exp(-2.0)), 60 / 320, 148 / 320, 124 / 320, 196 / 320],
            rtol=1e-4,
        )
        self.assertFalse(detections[1:].any())

    def test_yolo_without_candidates_returns_no_detections(self):
        interpreter = FakeInterpreter(yolo_outputs([]))
        model = TFLiteDetectionModel(
            interpreter, model_with_type(ModelTypeEnum.yologeneric), "cpu"
        )

        detections = model.detect_raw(np.zeros((1, 320, 320, 3), np.uint8))

        self.assertFalse(detections.any())

    def test_yolo_model_with_float_outputs_is_rejected(self):
        interpreter = FakeInterpreter(yolo_outputs([], np.float32))

        with self.assertRaisesRegex(ValueError, "int8 quantized"):
            TFLiteDetectionModel(
                interpreter, model_with_type(ModelTypeEnum.yologeneric), "cpu"
            )

    def test_unsupported_model_type_is_rejected(self):
        interpreter = FakeInterpreter(ssd_outputs([0.9]))

        with self.assertRaisesRegex(ValueError, "yolox is currently not supported"):
            TFLiteDetectionModel(
                interpreter, model_with_type(ModelTypeEnum.yolox), "cpu"
            )

    def test_edgetpu_compiled_model_is_explained(self):
        interpreter = FakeInterpreter(
            ssd_outputs([0.9]),
            allocate_error=RuntimeError(
                "Encountered unresolved custom op: edgetpu-custom-op."
            ),
        )

        with (
            self.assertLogs("frigate.detectors.detector_utils", "ERROR") as logs,
            self.assertRaises(RuntimeError),
        ):
            TFLiteDetectionModel(interpreter, model_with_type(ModelTypeEnum.ssd), "cpu")

        self.assertIn("compiled for the EdgeTPU", logs.output[0])


# candidates of the SSD model below, and its classes including the background
SSD_CANDIDATES = 200
SSD_CLASSES = 4
POST_PROCESS_OP = "TFLite_Detection_PostProcess"


def build_ssd_model(
    score_threshold: float,
    op_name: str = POST_PROCESS_OP,
    options: bytes | None = None,
) -> bytes:
    """Build a TFLite model of only the post processing that SSD models end in.

    Its inputs are the raw boxes and class scores, which an accelerator would
    provide. The field numbers are from TFLite's schema.fbs.
    """
    builder = flatbuffers.Builder(1024)

    def table(fields: dict[int, tuple[str, int]], size: int) -> int:
        builder.StartObject(size)
        for slot, (kind, value) in fields.items():
            if kind == "offset":
                builder.PrependUOffsetTRelativeSlot(slot, value, 0)
            elif kind == "int8":
                builder.PrependInt8Slot(slot, value, 0)
            else:
                builder.PrependUint32Slot(slot, value, 0)
        return builder.EndObject()

    def tables(offsets: list[int]) -> tuple[str, int]:
        builder.StartVector(4, len(offsets), 4)
        for offset in reversed(offsets):
            builder.PrependUOffsetTRelative(offset)
        return ("offset", builder.EndVector())

    def numbers(values: list[int]) -> tuple[str, int]:
        return ("offset", builder.CreateNumpyVector(np.array(values, np.int32)))

    if options is None:
        options = flexbuffers.Dumps(
            {
                "max_detections": 20,
                "max_classes_per_detection": 1,
                # stored as 32 bits, like the converter does
                "nms_score_threshold": float(np.float32(score_threshold)),
                "nms_iou_threshold": 0.5,
                "num_classes": SSD_CLASSES - 1,
                "y_scale": 10.0,
                "x_scale": 10.0,
                "h_scale": 5.0,
                "w_scale": 5.0,
            }
        )

    centers = np.random.default_rng(1).random((SSD_CANDIDATES, 2))
    anchors = np.hstack((centers, np.full_like(centers, 0.2))).astype(np.float32)
    buffers = tables(
        [
            table({}, 1),
            table(
                {
                    0: (
                        "offset",
                        builder.CreateNumpyVector(
                            np.frombuffer(anchors.tobytes(), np.uint8)
                        ),
                    )
                },
                1,
            ),
        ]
    )
    shapes = [
        [1, SSD_CANDIDATES, 4],
        [1, SSD_CANDIDATES, SSD_CLASSES],
        [SSD_CANDIDATES, 4],
        [1, 20, 4],
        [1, 20],
        [1, 20],
        [1],
    ]
    # tensors are float32, which is type 0, and only the anchors have a buffer
    tensors = tables(
        [
            table({0: numbers(shape), 2: ("uint32", int(i == 2))}, 5)
            for i, shape in enumerate(shapes)
        ]
    )
    operators = tables(
        [
            table(
                {
                    1: numbers([0, 1, 2]),
                    2: numbers([3, 4, 5, 6]),
                    5: (
                        "offset",
                        builder.CreateNumpyVector(np.frombuffer(options, np.uint8)),
                    ),
                },
                7,
            )
        ]
    )
    subgraphs = tables(
        [
            table(
                {
                    0: tensors,
                    1: numbers([0, 1]),
                    2: numbers([3, 4, 5, 6]),
                    3: operators,
                },
                5,
            )
        ]
    )
    # 32 is the code of a custom op
    op_code = table(
        {
            0: ("int8", 32),
            1: ("offset", builder.CreateString(op_name)),
            3: ("uint32", 32),
        },
        4,
    )
    builder.Finish(
        table(
            {0: ("uint32", 3), 1: tables([op_code]), 2: subgraphs, 4: buffers},
            5,
        ),
        b"TFL3",
    )
    return bytes(builder.Output())


class TestRaiseSsdScoreThreshold(unittest.TestCase):
    def setUp(self) -> None:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.path = os.path.join(tmp_dir.name, "model.tflite")

    def _raise(self, content: bytes, threshold: float = 0.39) -> bytes | None:
        Path(self.path).write_bytes(content)
        return raise_ssd_score_threshold(self.path, threshold)

    def _detect(
        self, content: bytes, boxes: np.ndarray, scores: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Get a model's detections, and how many boxes its last op output."""
        interpreter = Interpreter(model_content=content)
        model = TFLiteDetectionModel(
            interpreter, model_with_type(ModelTypeEnum.ssd), "edgetpu"
        )

        for details, value in zip(interpreter.get_input_details(), (boxes, scores)):
            interpreter.set_tensor(details["index"], value)

        interpreter.invoke()
        count = interpreter.get_tensor(model.tensor_output_details[3]["index"])
        return model._post_process_ssd(), int(count[0])

    def test_detections_are_unchanged(self) -> None:
        """Runs TFLite's own op, since the point is what it does differently."""
        original = build_ssd_model(1e-8)
        raised = self._raise(original)
        self.assertIsNotNone(raised)
        rng = np.random.default_rng(0)
        found = 0

        for highest in (0.0, 0.3, 0.45, 0.7, 1.0):
            with self.subTest(highest=highest):
                boxes = rng.normal(0, 1, (1, SSD_CANDIDATES, 4)).astype(np.float32)
                scores = rng.random((1, SSD_CANDIDATES, SSD_CLASSES)) ** 4 * highest
                scores = scores.astype(np.float32)

                expected, all_boxes = self._detect(original, boxes, scores)
                detections, boxes_left = self._detect(raised, boxes, scores)

                np.testing.assert_array_equal(detections, expected)
                self.assertLessEqual(boxes_left, all_boxes)
                found += np.count_nonzero(expected[:, 1])

                if highest < 0.39:
                    self.assertEqual(boxes_left, 0)

        self.assertGreater(found, 20)

    def test_nothing_else_in_the_model_changes(self) -> None:
        original = build_ssd_model(1e-8)
        raised = self._raise(original)

        changed = [i for i, (a, b) in enumerate(zip(original, raised)) if a != b]
        self.assertEqual(len(raised), len(original))
        self.assertLessEqual(changed[-1] - changed[0], 3)

    def test_higher_threshold_is_kept(self) -> None:
        self.assertIsNone(self._raise(build_ssd_model(0.5)))

    def test_other_files_are_left_for_the_interpreter(self) -> None:
        for name, content in (
            ("no post processing", build_ssd_model(1e-8, op_name="edgetpu-custom-op")),
            ("not a tflite model", b"not a model"),
            ("empty", b""),
            ("cut off", build_ssd_model(1e-8)[:60]),
            ("options are not a map", build_ssd_model(1e-8, options=b"\x01\x04\x01")),
            (
                "no threshold in the options",
                build_ssd_model(1e-8, options=flexbuffers.Dumps({"num_classes": 3})),
            ),
        ):
            with self.subTest(name):
                self.assertIsNone(self._raise(content))

        self.assertIsNone(raise_ssd_score_threshold(self.path + ".missing", 0.39))

    def test_edgetpu_loads_the_raised_model(self) -> None:
        config = SimpleNamespace(
            device="usb",
            model=SimpleNamespace(
                **{**model_with_type(ModelTypeEnum.ssd).model_dump(), "path": self.path}
            ),
        )

        for name, content, raised in (
            ("ssd", build_ssd_model(1e-8), True),
            ("other", build_ssd_model(1e-8, op_name="edgetpu-custom-op"), False),
        ):
            with (
                self.subTest(name),
                patch("frigate.detectors.plugins.edgetpu_tfl.load_delegate"),
                patch(
                    "frigate.detectors.plugins.edgetpu_tfl.TFLiteDetectionModel.__init__",
                    MagicMock(return_value=None),
                ),
                patch(
                    "frigate.detectors.plugins.edgetpu_tfl.Interpreter"
                ) as interpreter,
            ):
                Path(self.path).write_bytes(content)
                EdgeTpuTfl(config)

                kwargs = interpreter.call_args.kwargs
                # the interpreter only takes one of the two
                self.assertEqual(kwargs["model_path"], None if raised else self.path)
                # and the threshold has to be under the 0.4 Frigate filters by
                self.assertEqual(
                    kwargs["model_content"],
                    raise_ssd_score_threshold(self.path, 0.39),
                )
                self.assertEqual(kwargs["model_content"] is not None, raised)


if __name__ == "__main__":
    unittest.main(verbosity=2)
