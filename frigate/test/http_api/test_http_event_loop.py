"""Slow API handlers run in the threadpool, not on the event loop.

The event loop serves every request, including the auth check nginx makes for
each file it serves, so work done on it holds all of them up.
"""

import asyncio
from collections.abc import Callable
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.models import Event, Recordings, ReviewSegment, UserReviewStatus
from frigate.test.http_api.base_http_test import AuthTestClient, BaseTestHttp
from frigate.util.time import get_dst_transitions


def on_event_loop() -> bool:
    """Whether the calling thread is running an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False

    return True


class TestSlowHandlersLeaveEventLoop(BaseTestHttp):
    def setUp(self) -> None:
        super().setUp([Event, Recordings, ReviewSegment, UserReviewStatus])
        self.app = super().create_app()
        self.app.detected_frames_processor = MagicMock()
        self.ran_on_event_loop: list[bool] = []

    def _record(self, func: Callable) -> Callable:
        """Wrap a function the handler calls to note which thread it runs on."""

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self.ran_on_event_loop.append(on_event_loop())
            return func(*args, **kwargs)

        return wrapper

    def _assert_off_event_loop(self, path: str) -> None:
        with AuthTestClient(self.app) as client:
            response = client.get(path)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.ran_on_event_loop, [False])

    def test_latest_frame(self) -> None:
        processor = self.app.detected_frames_processor
        processor.get_current_frame_time.return_value = datetime.now().timestamp()
        processor.get_current_frame.side_effect = self._record(
            lambda *_: np.zeros((180, 320, 3), np.uint8)
        )

        self._assert_off_event_loop("/front_door/latest.webp")

    def test_recordings_summaries(self) -> None:
        self.insert_mock_recording("1")

        for path in ("/recordings/summary", "/front_door/recordings/summary"):
            self.ran_on_event_loop.clear()

            with (
                self.subTest(path),
                patch(
                    "frigate.api.record.get_dst_transitions",
                    self._record(get_dst_transitions),
                ),
            ):
                self._assert_off_event_loop(path)

    def test_review_summary(self) -> None:
        self.insert_mock_review_segment("1")

        with patch(
            "frigate.api.review.get_dst_transitions",
            self._record(get_dst_transitions),
        ):
            self._assert_off_event_loop("/review/summary")
