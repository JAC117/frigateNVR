"""Object counts and the activity snapshot follow each camera's activity."""

import json
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from frigate.camera.activity_manager import CameraActivityManager
from frigate.comms.dispatcher import Dispatcher
from frigate.config import FrigateConfig
from frigate.track.object_processing import TrackedObjectProcessor


def _config() -> FrigateConfig:
    return FrigateConfig(
        **{
            "mqtt": {"enabled": False},
            "cameras": {
                name: {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}
                        ]
                    },
                    "detect": {"width": 640, "height": 480, "fps": 5},
                    "objects": {"track": ["person", "car"]},
                    # both cameras see the yard
                    "zones": {"yard": {"coordinates": "0,0,1,0,1,1,0,1"}},
                }
                for name in ("front", "back")
            },
        }
    )


def _activity(*objects: dict[str, Any]) -> dict[str, Any]:
    return {
        "motion": False,
        "objects": [
            {
                "id": str(index),
                "label": "person",
                "stationary": False,
                "area": 1000,
                "ratio": 0.5,
                "score": 0.8,
                "sub_label": None,
                "current_zones": ["yard"],
                **obj,
            }
            for index, obj in enumerate(objects)
        ],
    }


class TestCameraActivityManager(unittest.TestCase):
    def setUp(self) -> None:
        subscriber = patch(
            "frigate.camera.activity_manager.CameraConfigUpdateSubscriber"
        )
        self.config_subscriber = subscriber.start().return_value
        self.config_subscriber.check_for_updates.return_value = {}
        self.addCleanup(subscriber.stop)

        self.config = _config()
        self.published: list[tuple[str, int]] = []
        self.manager = CameraActivityManager(
            self.config, lambda topic, count: self.published.append((topic, count))
        )

        # the first update of a camera publishes a count for every label
        for camera in self.config.cameras:
            self.manager.update_activity(camera, _activity())

        self.published.clear()

    def test_zone_shared_by_cameras_counts_both(self) -> None:
        self.manager.update_activity("front", _activity({}))
        self.published.clear()
        self.manager.update_activity("back", _activity({}, {"stationary": True}))

        counts = dict(self.published)
        self.assertEqual(counts["back/person"], 2)
        self.assertEqual(counts["back/person/active"], 1)
        self.assertEqual(counts["yard/person"], 3)
        self.assertEqual(counts["yard/person/active"], 2)
        # only the camera that was updated is published
        self.assertFalse([topic for topic in counts if topic.startswith("front/")])

    def test_score_change_updates_the_snapshot_without_counting(self) -> None:
        self.manager.update_activity("front", _activity({}))
        self.published.clear()

        with (
            patch.object(self.manager, "compare_camera_activity") as compare_camera,
            patch.object(self.manager, "compare_zone_activity") as compare_zones,
        ):
            self.manager.update_activity("front", _activity({"score": 0.9, "area": 9}))

        compare_camera.assert_not_called()
        compare_zones.assert_not_called()
        (obj,) = self.manager.last_camera_activity["front"]["objects"]
        self.assertEqual((obj["score"], obj["area"]), (0.9, 9))

    def test_every_field_that_counts_depend_on_is_noticed(self) -> None:
        for name, change, expected in (
            ("label", {"label": "car"}, {"front/person": 0, "yard/car": 1}),
            ("stationary", {"stationary": True}, {"front/person/active": 0}),
            ("zones", {"current_zones": []}, {"yard/person": 0}),
        ):
            with self.subTest(name):
                self.manager.update_activity("front", _activity({}))
                self.published.clear()
                self.manager.update_activity("front", _activity(change))

                counts = dict(self.published)
                self.assertEqual({**counts, **expected}, counts)

    def test_removed_camera_leaves_shared_zones(self) -> None:
        self.manager.update_activity("front", _activity({}))
        self.manager.update_activity("back", _activity({}))
        self.published.clear()

        self.config.cameras.pop("back")
        self.manager.remove_camera("back")

        self.assertEqual(dict(self.published)["yard/person"], 1)
        self.assertNotIn("back", self.manager.last_camera_activity)

    def test_new_label_gets_a_first_count_on_every_camera(self) -> None:
        for camera in self.config.cameras.values():
            camera.objects.track = ["person", "car", "dog"]

        self.config_subscriber.check_for_updates.return_value = {"objects": ["front"]}
        # nothing about the objects changed, only the labels that are tracked
        self.manager.update_activity("front", _activity())

        counts = dict(self.published)
        self.assertEqual(
            {topic: counts.get(topic) for topic in ("front/dog", "back/dog")},
            {"front/dog": 0, "back/dog": 0},
        )
        self.assertEqual(counts["yard/dog"], 0)


class TestActivitySnapshot(unittest.TestCase):
    def test_snapshot_does_not_change_the_activity(self) -> None:
        """The activity is shared with the thread that processes objects."""
        with (
            patch("frigate.camera.activity_manager.CameraConfigUpdateSubscriber"),
            patch("frigate.camera.activity_manager.EventMetadataPublisher"),
        ):
            dispatcher = Dispatcher(_config(), MagicMock(), MagicMock(), {}, [])

        activity = _activity({})
        dispatcher.camera_activity.last_camera_activity["front"] = activity
        publish = MagicMock()

        dispatcher.publish_runtime_snapshot(publish)

        snapshot = json.loads(publish.call_args_list[0].args[1])
        self.assertEqual(snapshot["front"]["objects"], activity["objects"])
        self.assertIn("config", snapshot["front"])
        self.assertEqual(activity, _activity({}))


class TestProcessorActivity(unittest.TestCase):
    def test_activity_does_not_wait_for_the_dispatcher_thread(self) -> None:
        """Requests to that thread queue behind its database work."""
        config = _config()
        dispatcher = MagicMock()

        with (
            patch("frigate.track.object_processing.CameraConfigUpdateSubscriber"),
            patch("frigate.track.object_processing.InterProcessRequestor") as requestor,
            patch("frigate.track.object_processing.DetectionPublisher"),
            patch("frigate.track.object_processing.EventUpdatePublisher"),
            patch("frigate.track.object_processing.EventEndSubscriber"),
            patch("frigate.track.object_processing.EventMetadataSubscriber"),
        ):
            processor = TrackedObjectProcessor(
                config, dispatcher, MagicMock(), MagicMock(), MagicMock()
            )

        self.addCleanup(processor.image_writer.shutdown)
        processor.camera_states["front"].update("front_frame0", 1000.0, {}, [], [])

        dispatcher.camera_activity.update_activity.assert_called_once_with(
            "front", {"motion": False, "objects": []}
        )
        requestor.return_value.send_data.assert_not_called()


if __name__ == "__main__":
    unittest.main()
