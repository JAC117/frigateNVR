"""Images of ended objects are written without holding up other cameras."""

import json
import os
import queue
import shutil
import tempfile
import threading
import time
import unittest
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np
from peewee import SqliteDatabase
from peewee_migrate import Router

from frigate.config import FrigateConfig
from frigate.events.maintainer import EventProcessor
from frigate.events.types import EventStateEnum
from frigate.models import Event
from frigate.track.object_processing import TrackedObjectProcessor
from frigate.track.tracked_object import TrackedObject

CAMERA = "cam"
FRAME_TIME = 1000.0


class TestEndedObjectImages(unittest.TestCase):
    def setUp(self) -> None:
        self.clips_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.clips_dir, ignore_errors=True)

        for name, path in (
            ("CLIPS_DIR", self.clips_dir),
            ("THUMB_DIR", os.path.join(self.clips_dir, "thumbs")),
        ):
            dir_patch = patch(f"frigate.track.tracked_object.{name}", path)
            dir_patch.start()
            self.addCleanup(dir_patch.stop)

        config = FrigateConfig(
            **{
                "mqtt": {"enabled": False},
                "snapshots": {"enabled": True},
                "cameras": {
                    CAMERA: {
                        "ffmpeg": {
                            "inputs": [
                                {
                                    "path": "rtsp://10.0.0.1:554/video",
                                    "roles": ["detect"],
                                }
                            ]
                        },
                        "detect": {"width": 320, "height": 240, "fps": 5},
                    }
                },
            }
        )

        # built without __init__, which connects to the other processes
        processor = TrackedObjectProcessor.__new__(TrackedObjectProcessor)
        threading.Thread.__init__(processor, daemon=True)
        processor.config = config
        processor.dispatcher = MagicMock()
        processor.event_sender = MagicMock()
        processor.requestor = MagicMock()
        processor.detection_publisher = MagicMock()
        processor.ptz_autotracker_thread = MagicMock()
        processor.frame_manager = MagicMock()
        processor.camera_config_subscriber = MagicMock()
        processor.camera_config_subscriber.check_for_updates.return_value = {}
        processor.sub_label_subscriber = MagicMock()
        processor.sub_label_subscriber.check_for_update.return_value = None
        processor.event_end_subscriber = MagicMock()
        processor.tracked_objects_queue = queue.Queue()
        processor.stop_event = threading.Event()
        processor.camera_states = {}
        processor.camera_states_lock = threading.Lock()
        processor.image_writer = ThreadPoolExecutor(max_workers=1)
        processor.ended_objects = deque()
        processor.create_camera_state(CAMERA)
        self.addCleanup(processor.image_writer.shutdown)

        self.processor = processor
        self.state = processor.camera_states[CAMERA]

    def _make_object(self, obj_id: str) -> TrackedObject:
        obj = TrackedObject(
            self.state.model,
            self.state.camera_config,
            self.processor.config.ui,
            self.state.frame_cache,
            {
                "id": obj_id,
                "label": "person",
                "frame_time": FRAME_TIME,
                "start_time": FRAME_TIME,
                "score": 0.9,
                "score_history": [0.9],
                "box": (100, 60, 160, 200),
                "area": 8400,
                "ratio": 0.43,
                "region": (0, 0, 320, 240),
                "centroid": (130, 130),
                "position_changes": 1,
                "motionless_count": 0,
                "attributes": [],
            },
        )
        obj.false_positive = False
        obj.thumbnail_data = {
            "frame_time": FRAME_TIME,
            "box": (100, 60, 160, 200),
            "area": 8400,
            "region": (0, 0, 320, 240),
            "score": 0.9,
            "attributes": [],
            "current_estimated_speed": 0,
        }
        self.state.frame_cache[FRAME_TIME] = {
            "frame": np.full((360, 320), 128, np.uint8),
            "object_id": obj_id,
        }
        self.state.tracked_objects[obj_id] = obj
        return obj

    def _end(self, obj: TrackedObject) -> None:
        for callback in self.state.callbacks["end"]:
            callback(CAMERA, obj, "cam_frame1", FRAME_TIME + 5)

    def _hold_image_writer(self) -> threading.Event:
        """Keep the image writer busy, as a slow encode would, until released."""
        release = threading.Event()
        self.addCleanup(release.set)
        self.processor.image_writer.submit(release.wait, 10)
        return release

    def _image_paths(self, obj_id: str) -> list[str]:
        return [
            os.path.join(self.clips_dir, f"{CAMERA}-{obj_id}-clean.webp"),
            os.path.join(self.clips_dir, "thumbs", CAMERA, f"{obj_id}.webp"),
        ]

    def _ended_ids(self) -> list[str]:
        return [
            c.args[0][4]["id"]
            for c in self.processor.event_sender.publish.call_args_list
            if c.args[0][1] == EventStateEnum.end
        ]

    def test_end_is_held_until_images_exist(self) -> None:
        """The API and embeddings read the images once they hear of the end."""
        release = self._hold_image_writer()
        images_at_publish: list[bool] = []
        self.processor.event_sender.publish.side_effect = lambda _: (
            images_at_publish.extend(map(os.path.exists, self._image_paths("1")))
        )

        # returns while the writer is still busy instead of waiting for it
        self._end(self._make_object("1"))
        self.processor.publish_ended_objects()

        self.assertEqual(self._ended_ids(), [])
        self.processor.dispatcher.publish.assert_not_called()

        release.set()
        self.processor.publish_ended_objects(wait=True)

        self.assertEqual(self._ended_ids(), ["1"])
        self.assertEqual(images_at_publish, [True, True])

        topic, message = self.processor.dispatcher.publish.call_args.args
        self.assertEqual(topic, "events")
        self.assertEqual(json.loads(message)["type"], "end")

        payload = self.processor.event_sender.publish.call_args.args[0]
        self.assertEqual((payload[3], payload[5]), ("cam_frame1", FRAME_TIME + 5))

    def test_images_survive_the_frame_leaving_the_camera_cache(self) -> None:
        release = self._hold_image_writer()
        self._end(self._make_object("1"))

        # what a resolution change does while the image is waiting
        self.state.tracked_objects.clear()
        self.state.frame_cache.clear()

        release.set()
        self.processor.publish_ended_objects(wait=True)

        for path in self._image_paths("1"):
            self.assertTrue(os.path.exists(path), path)

    def _save_event(self, saved_before: bool) -> Event | None:
        """Get the event that is saved for the object that ended.

        Args:
            saved_before: If the event was saved with a snapshot as it started
        """
        event_data = self.processor.event_sender.publish.call_args.args[0][4]
        # built without __init__, which connects to the other processes
        events = EventProcessor.__new__(EventProcessor)
        events.config = self.processor.config
        events.event_end_publisher = MagicMock()
        events.events_in_process = {
            event_data["id"]: {
                **event_data,
                "end_time": None,
                "has_clip": False,
                "has_snapshot": saved_before,
            }
        }
        database = SqliteDatabase(":memory:")

        with database.bind_ctx([Event]), database.connection_context():
            Router(database).run()
            events.handle_object_detection(EventStateEnum.end, CAMERA, event_data)
            return Event.get_or_none(Event.id == event_data["id"])

    def test_event_has_the_snapshot_that_was_written(self) -> None:
        for saved_before in (True, False):
            with self.subTest(saved_before=saved_before):
                obj = self._make_object("1")
                obj.obj_data["end_time"] = FRAME_TIME + 5
                self._end(obj)
                self.processor.publish_ended_objects(wait=True)

                self.assertTrue(self._save_event(saved_before).has_snapshot)

    def test_event_has_no_snapshot_if_writing_it_failed(self) -> None:
        """Otherwise the UI, notifications, and GenAI ask for a missing file."""
        for name, method, failure in (
            ("disk full", "write_snapshot_to_disk", {"side_effect": OSError("full")}),
            ("no image", "get_clean_webp", {"return_value": None}),
        ):
            with self.subTest(name):
                self.processor.event_sender.reset_mock()
                obj = self._make_object(name)
                obj.obj_data["end_time"] = FRAME_TIME + 5

                with patch.object(obj, method, **failure), self.assertLogs("frigate"):
                    self._end(obj)
                    self.processor.publish_ended_objects(wait=True)

                snapshot, thumbnail = self._image_paths(name)
                self.assertFalse(os.path.exists(snapshot))
                self.assertTrue(os.path.exists(thumbnail))

                # it still has to end, or it would stay in progress
                self.assertEqual(self._ended_ids(), [name])
                message = json.loads(self.processor.dispatcher.publish.call_args[0][1])
                self.assertFalse(message["after"]["has_snapshot"])

                # events keep a snapshot they had, but this one never existed
                event = self._save_event(saved_before=True)
                self.assertFalse(event.has_snapshot)
                self.assertEqual(event.end_time, FRAME_TIME + 5)

    def test_snapshot_is_written_if_the_thumbnail_fails(self) -> None:
        obj = self._make_object("1")
        obj.obj_data["end_time"] = FRAME_TIME + 5

        with (
            patch.object(obj, "write_thumbnail_to_disk", side_effect=OSError("full")),
            self.assertLogs("frigate.track.object_processing", "ERROR"),
        ):
            self._end(obj)
            self.processor.publish_ended_objects(wait=True)

        self.assertTrue(os.path.exists(self._image_paths("1")[0]))
        self.assertEqual(self._ended_ids(), ["1"])
        self.assertTrue(self._save_event(saved_before=True).has_snapshot)

    def test_event_keeps_its_snapshot_if_they_are_disabled_meanwhile(self) -> None:
        """Not writing a snapshot is only a failure if there should be one."""
        obj = self._make_object("1")
        obj.obj_data["end_time"] = FRAME_TIME + 5

        with (
            patch.object(self.processor, "should_save_snapshot", return_value=False),
            patch.object(self.processor, "should_retain_recording", return_value=True),
        ):
            self._end(obj)
            self.processor.publish_ended_objects(wait=True)

        self.assertTrue(self._save_event(saved_before=True).has_snapshot)

    def test_objects_end_in_order(self) -> None:
        for obj_id in ("1", "2", "3"):
            self._end(self._make_object(obj_id))

        self.processor.publish_ended_objects(wait=True)

        self.assertEqual(self._ended_ids(), ["1", "2", "3"])

    def test_object_without_images_ends_immediately(self) -> None:
        self._hold_image_writer()
        obj = self._make_object("1")
        obj.false_positive = True

        self._end(obj)

        self.assertEqual(self._ended_ids(), ["1"])
        self.processor.dispatcher.publish.assert_not_called()

    def test_run_publishes_end_without_new_frames(self) -> None:
        self._end(self._make_object("1"))
        self.processor.start()

        deadline = time.monotonic() + 10
        while not self._ended_ids() and time.monotonic() < deadline:
            time.sleep(0.01)

        self.assertEqual(self._ended_ids(), ["1"])
        self.processor.stop_event.set()
        self.processor.join(10)
        self.assertFalse(self.processor.is_alive())

    def test_shutdown_publishes_objects_still_waiting(self) -> None:
        release = self._hold_image_writer()
        self._end(self._make_object("1"))
        self.processor.stop_event.set()
        self.processor.start()
        release.set()
        self.processor.join(10)

        self.assertFalse(self.processor.is_alive())
        self.assertEqual(self._ended_ids(), ["1"])


if __name__ == "__main__":
    unittest.main()
