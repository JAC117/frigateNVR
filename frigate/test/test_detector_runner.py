"""Inferences of a detector process that overlap on one device."""

import queue
import threading
import time
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.detectors.plugins.edgetpu_tfl import EdgeTpuDetectorConfig
from frigate.object_detection.base import DetectorRunner, InferenceTracker

BASE = "frigate.object_detection.base"


class FakeDevice:
    """A device that runs one inference at a time, like a TPU.

    Each camera's input is filled with its number, which is also what is
    detected, so that a result shows which input it is for.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.on_run: Callable[[int], None] = lambda _: None
        self.on_finished: Callable[[int], None] = lambda _: None

    def detect_raw(self, tensor_input: np.ndarray) -> np.ndarray:
        number = int(tensor_input[0, 0, 0, 0])

        with self.lock:
            self.on_run(number)

        # processing the output doesn't need the device
        self.on_finished(number)
        return np.full((20, 6), number, np.float32)


class TestDetectorRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.device = FakeDevice()
        self.stop_event = threading.Event()
        self.addCleanup(self.stop_event.set)
        self.queue: queue.Queue[str] = queue.Queue()
        self.start_time = SimpleNamespace(value=0.0)
        self.published: queue.Queue[tuple[str, float]] = queue.Queue()

        self.runner = DetectorRunner(
            "test",
            self.queue,
            [],
            SimpleNamespace(value=0.0),
            self.start_time,
            MagicMock(),
            EdgeTpuDetectorConfig(type="edgetpu"),
            self.stop_event,
        )
        self.runner.pre_run_setup = MagicMock()
        self.runner.outputs = {
            f"cam{i}": {"np": np.zeros((20, 6), np.float32)} for i in range(10)
        }

        publisher = MagicMock()
        publisher.publish.side_effect = lambda name: self.published.put(
            (name, float(self.runner.outputs[name]["np"][0][0]))
        )

        for name, replacement in (
            ("LocalObjectDetector", MagicMock(side_effect=lambda **_: self.device)),
            ("ObjectDetectorPublisher", MagicMock(return_value=publisher)),
            (
                "map_input_frame",
                lambda _, name, __: np.full((1, 2, 2, 3), int(name[3:]), np.uint8),
            ),
        ):
            patcher = patch(f"{BASE}.{name}", replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _run(self) -> threading.Thread:
        """Run the process on a thread, storing the error it exits with."""
        self.error: Exception | None = None

        def run() -> None:
            try:
                self.runner.run()
            except Exception as e:
                self.error = e

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def test_device_runs_the_next_frame_while_one_is_processed(self) -> None:
        second_ran = threading.Event()
        overlapped: list[bool] = []

        self.device.on_run = lambda n: second_ran.set() if n == 2 else None
        self.device.on_finished = lambda n: (
            overlapped.append(second_ran.wait(5)) if n == 1 else None
        )

        self.queue.put("cam1")
        self.queue.put("cam2")
        self._run()

        self.published.get(timeout=10)
        self.published.get(timeout=10)
        self.assertEqual(overlapped, [True])

    def test_every_camera_gets_its_own_result(self) -> None:
        self.device.on_finished = lambda n: time.sleep(0.001 * (n % 3))
        self._run()

        for _ in range(20):
            for i in range(10):
                self.queue.put(f"cam{i}")

            results = dict(self.published.get(timeout=10) for _ in range(10))
            self.assertEqual(results, {f"cam{i}": float(i) for i in range(10)})

    def test_failure_on_either_thread_stops_the_process(self) -> None:
        """The watchdog restarts Frigate once the process is gone."""
        for failing in (1, 2):
            with self.subTest(failing=failing):
                self.runner.thread_error = None
                both_running = threading.Barrier(2)

                def fail(number: int, failing: int = failing) -> None:
                    # each thread has to have a frame, whichever is the main one
                    both_running.wait(5)
                    if number == failing:
                        raise RuntimeError("device was unplugged")

                self.device.on_finished = fail
                self.queue.put("cam1")
                self.queue.put("cam2")
                process = self._run()
                process.join(10)

                self.assertFalse(process.is_alive())
                self.assertIsInstance(self.error, RuntimeError)

    def test_stops_with_the_stop_event(self) -> None:
        process = self._run()
        self.queue.put("cam1")
        self.published.get(timeout=10)
        self.stop_event.set()
        process.join(10)

        self.assertFalse(process.is_alive())
        self.assertIsNone(self.error)
        self.assertEqual(self.start_time.value, 0.0)

    def test_queue_is_left_alone_while_an_inference_is_stuck(self) -> None:
        """Killing the process while it waits on the queue would lock it."""
        release = threading.Event()
        self.addCleanup(release.set)
        self.device.on_finished = lambda n: release.wait(20) if n == 1 else None

        with patch.object(InferenceTracker, "STUCK_SECONDS", 0.2):
            self._run()
            self.queue.put("cam1")
            # the other thread gives up on the queue after waiting for a second
            time.sleep(1.5)
            self.queue.put("cam2")

            with self.assertRaises(queue.Empty):
                self.published.get(timeout=1.5)

            self.assertEqual(self.queue.qsize(), 1)

            release.set()
            names = {self.published.get(timeout=10)[0] for _ in range(2)}

        self.assertEqual(names, {"cam1", "cam2"})

    def test_runs_one_at_a_time_if_the_model_only_loads_once(self) -> None:
        with (
            patch(
                f"{BASE}.LocalObjectDetector",
                side_effect=[self.device, ValueError("no TPU")],
            ),
            self.assertLogs(BASE, "WARNING"),
        ):
            self._run()
            self.queue.put("cam1")
            self.assertEqual(self.published.get(timeout=10), ("cam1", 1.0))

    def test_only_the_edgetpu_loads_the_model_twice(self) -> None:
        self.assertEqual(len(self.runner._create_detectors()), 2)

        self.runner.detector_config = SimpleNamespace(inference_threads=1)
        self.assertEqual(len(self.runner._create_detectors()), 1)


class TestInferenceTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.start_time = SimpleNamespace(value=0.0)
        self.durations: list[float] = []
        self.tracker = InferenceTracker(
            SimpleNamespace(update=self.durations.append), self.start_time
        )

    def _start(self, now: float) -> float:
        with patch(f"{BASE}.time.monotonic", return_value=now):
            return self.tracker.start()

    def test_start_time_is_of_the_oldest_inference(self) -> None:
        """The watchdog has to notice a stuck one while others still finish."""
        stuck = self._start(100.0)

        for now in (101.0, 102.0):
            self.tracker.finish(self._start(now), now + 0.5)
            self.assertEqual(self.start_time.value, 100.0)

        self.tracker.finish(stuck, 103.0)
        self.assertEqual(self.start_time.value, 0.0)

    def test_speed_leaves_out_waiting_on_the_previous_inference(self) -> None:
        """Users divide 1000 by the speed to see what the device can handle."""
        first = self._start(100.0)
        second = self._start(100.001)
        self.tracker.finish(first, 100.010)
        third = self._start(100.011)
        self.tracker.finish(second, 100.020)
        self.tracker.finish(third, 100.030)

        # started once the device was idle
        self.tracker.finish(self._start(101.0), 101.012)

        np.testing.assert_allclose(self.durations, [0.01, 0.01, 0.01, 0.012])

    def test_speed_when_finished_out_of_order(self) -> None:
        first = self._start(100.0)
        second = self._start(100.0)
        self.tracker.finish(first, 100.010)
        self.tracker.finish(second, 100.009)

        np.testing.assert_allclose(self.durations, [0.01, 0.0])
        self.assertEqual(self.start_time.value, 0.0)


if __name__ == "__main__":
    unittest.main()
