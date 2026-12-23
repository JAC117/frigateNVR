"""The embeddings loop keeps up with its queues without starving requests.

Every pass of the loop waits a moment for requests. Handling one queued message
per pass limited it to under 100 a second, so with 20 cameras at 5 fps it fell
further behind the longer it ran.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from frigate.config.camera.camera import CameraTypeEnum
from frigate.embeddings.maintainer import (
    CustomStateClassificationProcessor,
    EmbeddingMaintainer,
)
from frigate.events.types import EventStateEnum, EventTypeEnum

CAMERA = "cam"


def _frame_update(index: int) -> tuple:
    return ("video", (CAMERA, "cam_frame0", float(index), [], [], []))


def _event_update(index: int) -> tuple:
    return (
        EventTypeEnum.tracked_object,
        EventStateEnum.update,
        CAMERA,
        "cam_frame0",
        {"id": str(index), "label": "person"},
        float(index),
    )


class TestEmbeddingsLoop(unittest.TestCase):
    QUEUES = (
        ("detection_subscriber", _frame_update),
        ("event_subscriber", _event_update),
    )

    def setUp(self) -> None:
        self.calls: list[str] = []

    def _make_maintainer(self) -> EmbeddingMaintainer:
        """Build a maintainer with a state classification model on one camera."""
        maintainer = EmbeddingMaintainer.__new__(EmbeddingMaintainer)
        maintainer.config = SimpleNamespace(
            cameras={
                CAMERA: SimpleNamespace(
                    type=CameraTypeEnum.generic, frame_shape_yuv=(6, 4)
                )
            },
            classification=SimpleNamespace(
                custom={
                    "model": SimpleNamespace(
                        enabled=True,
                        state_config=SimpleNamespace(cameras={CAMERA: None}),
                    )
                }
            ),
            semantic_search=SimpleNamespace(enabled=False),
        )
        maintainer.metrics = MagicMock()
        maintainer._published_devices = {}
        maintainer.detected_license_plates = {}
        maintainer.frame_manager = MagicMock()
        maintainer.requestor = MagicMock()
        maintainer.detection_publisher = MagicMock()
        maintainer.event_metadata_publisher = MagicMock()

        processor = MagicMock(spec=CustomStateClassificationProcessor)
        processor.process_frame.side_effect = lambda *_: self.calls.append("message")
        processor.drain_results.return_value = []
        maintainer.realtime_processors = [processor]
        maintainer.post_processors = []

        maintainer.embeddings_responder = MagicMock()
        maintainer.embeddings_responder.check_for_request.side_effect = lambda _: (
            self.calls.append("requests")
        )

        for name, empty in (
            ("event_subscriber", None),
            ("event_end_subscriber", None),
            ("recordings_subscriber", None),
            ("review_subscriber", None),
            ("detection_subscriber", (None, None)),
            ("event_metadata_subscriber", (None, None)),
            ("enrichment_config_subscriber", (None, None)),
        ):
            subscriber = MagicMock()
            subscriber.check_for_update.return_value = empty
            setattr(maintainer, name, subscriber)

        maintainer.config_updater = MagicMock()
        maintainer.config_updater.check_for_updates.return_value = {}
        return maintainer

    def _run(self, queue: str, messages: list, passes: int, max_drain: float) -> None:
        """Run the loop for a number of passes with messages already queued."""
        self.calls.clear()
        maintainer = self._make_maintainer()
        maintainer.stop_event = MagicMock()
        maintainer.stop_event.is_set.side_effect = [False] * passes + [True]
        subscriber = getattr(maintainer, queue)
        empty = subscriber.check_for_update.return_value
        subscriber.check_for_update.side_effect = lambda: (
            messages.pop(0) if messages else empty
        )

        with patch("frigate.embeddings.maintainer.MAX_DRAIN_SECONDS", max_drain):
            maintainer.run()

    def test_one_pass_handles_every_queued_message(self) -> None:
        for queue, message in self.QUEUES:
            with self.subTest(queue):
                self._run(
                    queue, [message(i) for i in range(200)], passes=1, max_drain=60
                )

                self.assertEqual(self.calls, ["requests"] + ["message"] * 200)

    def test_requests_get_a_turn_when_messages_are_slow(self) -> None:
        for queue, message in self.QUEUES:
            with self.subTest(queue):
                # as if each message took longer than the limit to process
                self._run(queue, [message(i) for i in range(3)], passes=3, max_drain=0)

                self.assertEqual(self.calls, ["requests", "message"] * 3)

    def test_message_that_is_skipped_does_not_end_the_drain(self) -> None:
        """Most frames belong to cameras without a feature that uses them."""
        self._run(
            "detection_subscriber",
            [("video", ("other", "f", 1.0, [], [], [])), _frame_update(2)],
            passes=1,
            max_drain=60,
        )

        self.assertEqual(self.calls, ["requests", "message"])


if __name__ == "__main__":
    unittest.main()
