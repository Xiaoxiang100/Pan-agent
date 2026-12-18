import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import keeper
from keeper import (
    BUSY_GRACE, CHUNK, IDLE_GRACE, MIB, DriverError, Gate, Hourly, Sample,
    desired_padding, handoff, identify_owner, lock_held,
)


class PolicyTest(unittest.TestCase):
    def test_idle_wait_and_immediate_training_preemption(self):
        gate = Gate()
        self.assertEqual(gate.mode(0, {}, False, False, None), "idle_wait")
        self.assertEqual(gate.mode(IDLE_GRACE - 1, {}, False, False, None), "idle_wait")
        self.assertEqual(gate.mode(IDLE_GRACE, {}, False, False, None), "idle_keeper")
        self.assertEqual(gate.mode(IDLE_GRACE + .02, {43: MIB}, False, False, None),
                         "business_warmup")
        self.assertEqual(gate.mode(IDLE_GRACE + BUSY_GRACE + 1, {43: MIB}, False, True, None),
                         "memory_only")

    def test_reservation_blocks_train_to_score_gap(self):
        gate = Gate()
        gate.mode(0, {123: MIB}, False, True, None)
        self.assertEqual(gate.mode(BUSY_GRACE, {123: MIB}, False, True, None), "memory_only")
        self.assertEqual(gate.mode(100, {}, False, True, None), "reserved")
        self.assertEqual(gate.mode(200, {}, False, True, None), "reserved")
        self.assertEqual(gate.mode(201, {124: MIB}, False, True, None), "business_warmup")
        self.assertEqual(gate.mode(201 + BUSY_GRACE, {124: MIB}, False, True, None),
                         "memory_only")

    def test_handoff_and_unknown_usage_reset_idle_timer(self):
        gate = Gate()
        gate.mode(0, {}, False, False, None)
        self.assertEqual(gate.mode(100, {}, False, False, "handoff"), "handoff")
        self.assertEqual(gate.mode(101, {}, False, False, None), "idle_wait")
        self.assertEqual(gate.mode(102, {}, True, False, None), "unidentified")
        self.assertEqual(gate.mode(200, {}, False, False, None), "idle_wait")

    def test_padding_accounts_for_existing_context_and_has_no_positive_feedback(self):
        total = 81920 * MIB
        before = Sample(total, 77700 * MIB, 3103 * MIB, 65, {})
        self.assertEqual(desired_padding(before, 0, 0) // MIB, 1408)
        owned = 1438 * MIB
        during = Sample(total, 76700 * MIB, 4541 * MIB, 65, {})
        self.assertEqual(desired_padding(during, owned, 1024 * MIB) // MIB, 1024)
        full = Sample(total, 74500 * MIB, 5500 * MIB + owned, 55, {})
        self.assertEqual(desired_padding(full, owned, 1024 * MIB), 0)

    def test_host_pid_requires_allocation_challenge_and_reversal(self):
        before = {501: 3100 * MIB}
        initial = {**before, 601: 450 * MIB}
        changed = {**before, 601: 450 * MIB + CHUNK}
        self.assertEqual(identify_owner(before, initial, changed, initial), 601)
        with self.assertRaises(DriverError):
            identify_owner(before, initial, {**changed, 602: MIB}, initial)
        with self.assertRaises(DriverError):
            identify_owner(before, initial, changed, changed)

    def test_hourly_coverage_splits_boundaries_and_skips_gaps(self):
        tracker = Hourly()
        passing = Sample(100, 94, 6, 11, {})
        early = Sample(100, 96, 4, 12, {})
        tracker.update(3599.5, passing)
        tracker.update(3600.5, early)
        tracker.update(3601.5, early)
        tracker.update(3609.5, early)
        old, new = tracker.report()
        self.assertEqual((old["coverage_seconds"], old["both_thresholds_percent"]), (.5, 100))
        self.assertEqual((new["coverage_seconds"], new["both_thresholds_percent"]), (1.5, 33.3))


class ObserverTest(unittest.TestCase):
    def test_stale_error_or_new_pid_yields_immediately(self):
        observer = object.__new__(keeper.IdleObserver)
        now = keeper.time.monotonic()
        sole = Sample(81920, 76000, 5100, 20, {123: 5090})
        observer.latest = (now, sole)
        self.assertTrue(observer.alone(123))
        observer.latest = (now, Sample(81920, 76000, 5100, 20, {123: 5090, 456: 10}))
        self.assertFalse(observer.alone(123))
        observer.latest = (now - 1, sole)
        self.assertFalse(observer.alone(123))
        observer.latest = None
        self.assertFalse(observer.alone(123))


class HandoffTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.lock = Path(directory.name) / "launch.lock"
        self.lock.touch()
        self.before = {"business_nvml_pids": [], "training_lock_held": False, "used_mib": 9}

    def test_launch_holds_handoff_until_background_worker_confirmed(self):
        def command(*args):
            self.assertTrue(lock_held(self.lock))
            return subprocess.CompletedProcess(args[0], 0)

        def current():
            self.assertTrue(lock_held(self.lock))
            return {"sample_monotonic": keeper.time.monotonic(),
                    "training_lock_held": True, "business_nvml_pids": [123]}

        responses = iter((lambda: self.before, current))
        with (patch.object(keeper, "handoff_lock", return_value=self.lock),
              patch.object(keeper, "wait_released") as released,
              patch.object(keeper, "status", side_effect=lambda gpu: next(responses)()),
              patch.object(keeper.subprocess, "run", side_effect=command)):
            self.assertEqual(handoff("gpu", ["tmux-launcher"], detached=True), 0)
            released.assert_called_once_with(["gpu"], {"handoff", "paused"})
        self.assertFalse(lock_held(self.lock))

    def test_failed_launch_releases_handoff_reservation(self):
        with (patch.object(keeper, "handoff_lock", return_value=self.lock),
              patch.object(keeper, "wait_released"),
              patch.object(keeper, "status", return_value=self.before),
              patch.object(keeper.subprocess, "run",
                           return_value=subprocess.CompletedProcess(["failed"], 9))):
            self.assertEqual(handoff("gpu", ["failed"], detached=True), 9)
        self.assertFalse(lock_held(self.lock))

    def test_running_business_prevents_detached_launch(self):
        self.before["business_nvml_pids"] = [123]
        with (patch.object(keeper, "handoff_lock", return_value=self.lock),
              patch.object(keeper, "wait_released"),
              patch.object(keeper, "status", return_value=self.before),
              patch.object(keeper.subprocess, "run") as run):
            with self.assertRaisesRegex(RuntimeError, "active or reserved workload"):
                handoff("gpu", ["tmux-launcher"], detached=True)
            run.assert_not_called()
        self.assertFalse(lock_held(self.lock))


    def test_cooperative_foreground_unlocks_only_after_release(self):
        def run(*args, **kw):
            self.assertTrue(lock_held(self.lock))
            self.assertTrue(lock_held(permit))
            self.assertIsNone(keeper.blocked("gpu"))
            keeper.pause_file("gpu").touch()
            self.assertEqual(keeper.blocked("gpu"), "paused")
            return subprocess.CompletedProcess(args, 0)
        permit = self.lock.with_name("gpu.cooperative.lock")
        permit.touch()
        with (patch.object(keeper, "ROOT", self.lock.parent),
              patch.object(keeper, "handoff_lock", return_value=self.lock),
              patch.object(keeper, "wait_released") as released,
              patch.object(keeper, "status", return_value=self.before),
              patch.object(keeper.subprocess, "run", side_effect=run)):
            self.assertEqual(handoff("gpu", ["train"], False, True), 0)
            released.assert_called_once_with(["gpu"], {"handoff", "paused"})
        self.assertFalse(lock_held(permit))
        self.assertFalse(lock_held(self.lock))

    def test_strict_util_and_memory_thresholds(self):
        t = Hourly()
        t.update(0, Sample(100, 94, 6, 10, {}))
        t.update(1, Sample(100, 95, 5, 11, {}))
        t.update(2, Sample(100, 94, 6, 11, {}))
        self.assertEqual(t.report()[0]["both_thresholds_percent"], 0)


if __name__ == "__main__":
    unittest.main()
