"""Work on a frame that depends on the size of what is used of it.

These run on every frame or object update, where handling all of a 4K frame to
use a small part of it adds up.
"""

import unittest
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np

from frigate.camera.state import CameraState
from frigate.config import FrigateConfig
from frigate.detectors.detector_config import ModelConfig, PixelFormatEnum
from frigate.track.tracked_object import TrackedObject
from frigate.util.image import (
    calculate_snapshot_region,
    convert_yuv_crop,
    create_thumbnail,
    get_snapshot_bytes,
    yuv_region_2_rgb,
)
from frigate.util.object import create_tensor_input

WIDTH, HEIGHT = 1280, 720
CAMERA = "cam"


def make_frame(width: int = WIDTH, height: int = HEIGHT, seed: int = 0) -> np.ndarray:
    """Make an I420 frame of colored shapes on a gradient."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    bgr = np.stack(
        (x * 255 // width, y * 255 // height, (x + y) * 255 // (width + height)), -1
    ).astype(np.uint8)

    for _ in range(40):
        center = (int(rng.integers(width)), int(rng.integers(height)))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.circle(bgr, center, int(rng.integers(5, 90)), color, -1)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)


def make_config(width: int = WIDTH, height: int = HEIGHT) -> FrigateConfig:
    return FrigateConfig(
        **{
            "mqtt": {"enabled": False},
            "cameras": {
                CAMERA: {
                    "ffmpeg": {
                        "inputs": [{"path": "rtsp://10.0.0.1/", "roles": ["detect"]}]
                    },
                    "detect": {"width": width, "height": height, "fps": 5},
                }
            },
        }
    )


def make_object(frame_time: float, score: float) -> dict[str, Any]:
    """Make an object as the detection process sends it."""
    return {
        "id": "1",
        "label": "person",
        "frame_time": frame_time,
        "start_time": 0.0,
        "score": score,
        "score_history": [score],
        "box": (100, 100, 200, 300),
        "area": 20000,
        "ratio": 0.5,
        "region": (0, 0, 320, 320),
        "centroid": (150, 200),
        "position_changes": 1,
        "motionless_count": 0,
        "attributes": [],
    }


class TestConvertYuvCrop(unittest.TestCase):
    def test_same_pixels_as_cropping_the_converted_frame(self) -> None:
        frame = make_frame()

        for code in (cv2.COLOR_YUV2BGR_I420, cv2.COLOR_YUV2RGB_I420):
            converted = cv2.cvtColor(frame, code)

            for crop in (
                (0, 0, WIDTH, HEIGHT),
                (100, 200, 400, 500),
                # chroma pixels that are partly outside of the crop
                (101, 203, 402, 505),
                (101, 200, 102, 201),
                # past the bottom right
                (1100, 600, 1500, 900),
                # nothing
                (100, 100, 100, 200),
                (1300, 100, 1400, 200),
            ):
                with self.subTest(code=code, crop=crop):
                    x1, y1, x2, y2 = crop
                    np.testing.assert_array_equal(
                        convert_yuv_crop(frame, crop, code), converted[y1:y2, x1:x2]
                    )

    def test_thumbnail_for_genai_is_unchanged(self) -> None:
        frame = make_frame()
        converted = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420)
        # the region around this box is 500 px, starting at 370, 150
        expected = cv2.imencode(
            ".jpg", converted[150:650, 370:870], [int(cv2.IMWRITE_JPEG_QUALITY), 100]
        )[1]

        self.assertEqual(
            create_thumbnail(frame, (600, 350, 640, 450)), expected.tobytes()
        )


class TestTensorInput(unittest.TestCase):
    def _model(self, **kwargs) -> ModelConfig:
        return ModelConfig(width=320, height=320, **kwargs)

    def test_large_region_looks_the_same(self) -> None:
        frame = make_frame()
        rgb = cv2.cvtColor(frame, cv2.COLOR_YUV2RGB_I420)

        for region in ((0, 0, 720, 720), (333, 77, 973, 717), (560, 0, 1280, 720)):
            with self.subTest(region=region):
                x1, y1, x2, y2 = region
                expected = cv2.resize(rgb[y1:y2, x1:x2], (320, 320))
                actual = create_tensor_input(frame, self._model(), region)

                self.assertEqual(actual.shape, (1, 320, 320, 3))
                difference = np.abs(actual[0].astype(int) - expected)
                self.assertLess(difference.mean(), 2)

    def test_pixel_format_of_a_large_region(self) -> None:
        frame = make_frame()
        rgb = create_tensor_input(frame, self._model(), (0, 0, 640, 640))
        bgr = create_tensor_input(
            frame,
            self._model(input_pixel_format=PixelFormatEnum.bgr),
            (0, 0, 640, 640),
        )

        np.testing.assert_array_equal(rgb, bgr[..., ::-1])

    def test_region_of_the_input_size_is_not_resized(self) -> None:
        frame = make_frame()
        rgb = cv2.cvtColor(frame, cv2.COLOR_YUV2RGB_I420)

        np.testing.assert_array_equal(
            create_tensor_input(frame, self._model(), (100, 200, 420, 520))[0],
            rgb[200:520, 100:420],
        )

    def test_region_past_the_frame_is_padded(self) -> None:
        """A frame can be smaller than the region that a model needs."""
        frame = make_frame(640, 360)
        region = (0, 0, 640, 640)
        expected = cv2.resize(yuv_region_2_rgb(frame, region), (320, 320))
        actual = create_tensor_input(frame, self._model(), region)[0]

        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual[200:].max(), 0)


class TestCurrentFrame(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = make_frame()
        frame_manager = MagicMock()
        frame_manager.get.return_value = self.frame
        self.state = CameraState(CAMERA, make_config(), frame_manager, MagicMock())
        self.state.update("frame0", 1.0, {}, [], [])

    def test_frame_is_resized_if_nothing_is_drawn(self) -> None:
        nothing = {"bounding_boxes": None, "mask": 0}

        for height, shape in ((360, (360, 640, 3)), (275, (275, 488, 3))):
            with self.subTest(height=height):
                frame = self.state.get_current_frame(nothing, height)
                expected = cv2.resize(
                    cv2.cvtColor(self.frame, cv2.COLOR_YUV2BGR_I420),
                    shape[1::-1],
                    interpolation=cv2.INTER_AREA,
                )

                self.assertEqual(frame.shape, shape)
                difference = np.abs(frame.astype(int) - expected)
                self.assertLess(difference.mean(), 2)

    def test_frame_keeps_its_size_otherwise(self) -> None:
        for draw_options, height in (
            ({"mask": 1}, 360),
            ({}, HEIGHT),
            ({}, HEIGHT * 2),
            ({}, None),
            # left for the API to reject
            ({}, 0),
        ):
            with self.subTest(draw_options=draw_options, height=height):
                frame = self.state.get_current_frame(draw_options, height)
                self.assertEqual(frame.shape, (HEIGHT, WIDTH, 3))


class TestSnapshotCrop(unittest.TestCase):
    def _object(self, frame: np.ndarray, box: tuple[int, int, int, int]):
        height, width = frame.shape[0] * 2 // 3, frame.shape[1]
        config = make_config(width, height)
        obj = TrackedObject(
            config.models[0],
            config.cameras[CAMERA],
            config.ui,
            {1.0: {"frame": frame, "object_id": "1"}},
            make_object(1.0, 0.9),
        )
        obj.thumbnail_data = {
            "frame_time": 1.0,
            "box": box,
            "area": 5000,
            "region": (0, 0, 320, 320),
            "score": 0.9,
            "attributes": [{"label": "face", "box": box, "score": 0.8}],
            "current_estimated_speed": 0,
        }
        return obj

    def test_snapshots_are_unchanged(self) -> None:
        for size, box in (
            ((WIDTH, HEIGHT), (600, 300, 700, 500)),
            # the label is drawn elsewhere if there is no room above the box
            ((WIDTH, HEIGHT), (0, 0, 61, 83)),
            ((WIDTH, HEIGHT), (1201, 641, 1279, 719)),
            # most of the frame, and a frame smaller than the crop
            ((WIDTH, HEIGHT), (100, 20, 1200, 700)),
            ((320, 240), (100, 100, 150, 200)),
        ):
            frame = make_frame(*size)
            obj = self._object(frame, box)

            for options in (
                {"crop": True, "height": 175},
                {"crop": True, "height": 270, "bounding_box": True, "timestamp": True},
                {"crop": True},
                {"bounding_box": True, "height": 270},
                {},
            ):
                with self.subTest(size=size, box=box, **options):
                    expected, _ = get_snapshot_bytes(
                        cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420),
                        1.0,
                        ext="png",
                        **options,
                        label="person",
                        box=box,
                        score=0.9,
                        area=5000,
                        attributes=obj.thumbnail_data["attributes"],
                        color=obj.colormap.get("person", (255, 255, 255)),
                        timestamp_style=obj.camera_config.timestamp_style,
                    )
                    actual, _ = obj.get_img_bytes("png", **options)
                    self.assertEqual(actual, expected)

        np.testing.assert_array_equal(frame, make_frame(*size))

    def test_only_the_crop_is_converted(self) -> None:
        frame = make_frame()
        box = (600, 300, 700, 500)
        x1, y1, x2, y2 = calculate_snapshot_region((HEIGHT, WIDTH), box)
        # anything outside of the crop, with its odd edges, doesn't matter
        blank = np.zeros((HEIGHT, WIDTH), np.uint8)
        blank[y1 : y2 + 1, x1 : x2 + 1] = 1
        partial = frame.copy()
        partial[:HEIGHT][blank == 0] = 0

        self.assertEqual(
            self._object(partial, box).get_thumbnail("png"),
            self._object(frame, box).get_thumbnail("png"),
        )


if __name__ == "__main__":
    unittest.main()
