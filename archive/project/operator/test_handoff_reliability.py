"""Fault injection against temporary records only. Never contact a room or send a message."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import handoff as h
import notifier
import round as clock


class HandoffReliability(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(h, "AUDIT", self.root))
        self.enterContext(patch.object(h, "MIN_ROUND_INTERVAL_SEC", 0))
        self.enterContext(patch.object(h, "notify", return_value={}))
        self.enterContext(patch.object(h, "update_progress_board"))
        self.enterContext(patch.object(h, "check_stage_prereqs"))
        self.enterContext(patch.object(h, "preflight_clients", return_value={"astra": "", "gemini": ""}))
        self.enterContext(patch.object(h, "start_progress_watcher", return_value=None))
        self.room = dict(best_run=dict(psnr=43., model="m"), tag_matches_submission=True, final_md_exists=True,
                         research_md_exists=True, matches_operator_template=True)
        self.enterContext(patch.object(h, "audit_room", return_value=self.room))
        self.enterContext(patch.object(h, "query_model_router",
                                       return_value={"ok": False, "action": None, "error": "stub"}))
        self.ctl = self.enterContext(patch.object(h, "run_panctl", side_effect=self.panctl))
        self.client = self.enterContext(patch.object(h, "run_single_session", side_effect=self.session))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    @staticmethod
    def session(agent, *args, results, **kwargs):
        results[agent] = {"returncode": 0, "session_id": f"{agent}-{args[1].name}"}

    @staticmethod
    def panctl(*args, **kwargs):
        payload = dict(start=1, hard_end=2, archived=True)
        return subprocess.CompletedProcess([], 0, json.dumps(payload), "")

    def launch(self, *args):
        with patch.object(sys, "argv", ["handoff.py", "run", "--ignore-quota-check", *args]):
            return h.main()

    def test_crashed_client_archived_no_handoff(self):
        self.client.side_effect = OSError("client failed")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.launch("--continue-policy", "always"), 3)
        self.assertEqual([c.args[0] for c in self.ctl.call_args_list].count("start"), 1)
        self.assertEqual(self.ctl.call_args.args, ("archive", self.ctl.call_args.args[1], "1"))
        summary = json.loads(next(self.root.rglob("*summary.json")).read_text())
        self.assertEqual(summary["handoff_decision"], "stop_incomplete_round")
        self.assertTrue(all(r["returncode"] for r in summary["sessions"].values()))

    def test_tag_matters_even_above_target(self):
        self.room["tag_matches_submission"] = False
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.launch(), 3)

    def test_over_param_budget_best_run_fails_submission(self):
        self.room["best_run"] = dict(psnr=43.5, model="huge", parameters=1_500_000)
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.launch(), 3)
        summary = json.loads(next(self.root.rglob("*summary.json")).read_text())
        self.assertEqual(summary["handoff_decision"], "stop_incomplete_round")
        self.assertTrue(any("1500000" in err for err in summary["submission_errors"]))

    def test_both_above_target_stops(self):
        self.assertEqual(self.launch("--single-stage"), 0)
        self.assertEqual(self.client.call_count, 2)
        self.assertEqual(json.loads(next(self.root.rglob("*summary.json")).read_text())["handoff_decision"],
                         "target_reached_all")

    def test_lost_archive_never_starts_next_round(self):
        def broken(*args, **kwargs):
            if args[0] == "archive":
                return subprocess.CompletedProcess([], 0, '{"archived":false}', "")
            return self.panctl(*args)
        self.ctl.side_effect = broken
        with self.assertRaisesRegex(RuntimeError, "archive"):
            self.launch("--continue-policy", "always")
        self.assertEqual(self.client.call_count, 2)

    def test_auto_resume_after_summary(self):
        path = self.root / "handoff/stage1_wv2_r1_test_summary.json"
        path.parent.mkdir()
        path.write_text(json.dumps(dict(round=1, handoff_decision="auto_handoff_next_round")))
        self.assertEqual(self.launch("--single-stage"), 0)
        self.assertEqual([c.args[4] for c in self.ctl.call_args_list if c.args[0] == "start"], ["2"])

    def test_legacy_always_handoff_skips_extra_round_after_target(self):
        stage = "stage2_gf2"
        tag = f"{stage}_r1_legacy"
        archive = self.root / "rounds" / tag
        archive.mkdir(parents=True)
        agents = ["astra", "gemini"]
        clock_record = dict(stage=stage, round=1, start=1, status="stopped", participants=agents)
        (archive / "round.json").write_text(json.dumps(clock_record))
        handoff = self.root / "handoff" / f"{tag}_summary.json"
        handoff.parent.mkdir()
        handoff.write_text(json.dumps({
            "stage": stage,
            "round": 1,
            "clock": clock_record,
            "archive_stdout": json.dumps({"archived": True, "path": str(archive)}),
            "submission_errors": [],
            "sessions": {agent: {"returncode": 0} for agent in agents},
            "target_reached": dict.fromkeys(agents, True),
            "handoff_decision": "auto_handoff_next_round",
            "next_plan": {"stage": stage, "number": 2, "hours": 24, "remaining": 1},
            "run_options": {"continue_policy": "always"},
        }))
        self.assertEqual(self.launch(), 0)
        self.assertEqual([c.args[2] for c in self.ctl.call_args_list if c.args[0] == "start"], ["stage3_wv3"])

    def test_restart_after_archive_before_summary_does_not_replay_round(self):
        launch_dir = self.root / "sessions/stage2_gf2_r1_interrupted"
        launch_dir.mkdir(parents=True)
        (launch_dir / "round.json").write_text(json.dumps({"agents": ["astra", "gemini"]}))
        with self.assertRaisesRegex(SystemExit, "already started"):
            self.launch("--stage", "stage2_gf2")
        self.assertFalse(any(c.args[0] == "start" for c in self.ctl.call_args_list))

    def test_saved_command_cannot_replay_completed_round(self):
        below_target = dict(self.room, best_run=dict(psnr=41., model="m"))
        h.audit_room.side_effect = [below_target, below_target, self.room, self.room]
        with patch.object(h, "MIN_ROUND_INTERVAL_SEC", 10), patch.object(h.time, "sleep") as sleep:
            self.assertEqual(self.launch("--single-stage"), 0)
        sleep.assert_called_once()
        self.assertGreater(sleep.call_args.args[0], 0)
        summary = json.loads(next(self.root.rglob("stage1_wv2_r1_*_summary.json")).read_text())
        cmd = shlex.split(summary["next_command"])
        with self.assertRaisesRegex(SystemExit, "already has a summary"):
            self.launch(*cmd[cmd.index("run") + 1:])
        self.assertEqual([c.args[4] for c in self.ctl.call_args_list if c.args[0] == "start"], ["1", "2"])

    def test_paused_preserves_agent_and_policy_without_start(self):
        with patch.object(h, "enforce_quota_before_round", return_value=(False, {})), \
                patch.object(sys, "argv", ["handoff.py","run","--start-round","2","--agents","gemini",
                                          "--gemini-model","custom name","--continue-policy","either"]):
            self.assertEqual(h.main(), 75)
        self.ctl.assert_not_called()
        cmd = shlex.split(json.loads(next(self.root.rglob("*low_quota.json")).read_text())["resume_command"])
        for flag, value in (("--agents", "gemini"), ("--gemini-model", "custom name"),
                            ("--continue-policy", "either"), ("--start-round", "2")):
            self.assertEqual(cmd[cmd.index(flag)+1], value)

    def test_no_start_for_invalid_inputs(self):
        for opts in (["--hours","nan"], ["--agents","astra,astra"], ["--agents","unknown"],
                     ["--agents",""], ["--start-round","0"], ["--grace-hours","-1"]):
            with self.assertRaises(SystemExit):
                self.launch(*opts)
        self.ctl.assert_not_called()

    def test_event_log_full_does_not_break_orchestrator(self):
        with patch.object(notifier,"load_config",return_value={}), patch.object(notifier,"AUDIT", self.root), \
                patch.object(notifier,"EVENTS_LOG",self.root), self.assertLogs(level="ERROR"):
            self.assertEqual(notifier.notify("test", "ok", "")["title"], "ok")

    def test_no_archive_clobber_or_wrong_clock(self):
        state = self.root / "round.json"
        state.write_text('{"status":"stopped","start":123}')
        (self.root / "rounds/same").mkdir(parents=True)
        with patch.object(clock, "STATE", state), patch.object(clock, "AUDIT", self.root):
            with self.assertRaises(FileExistsError):
                clock.archive_clock("same")
            with self.assertRaises(SystemExit):
                clock.archive_clock("new", "999")
            self.assertTrue(state.exists())

class DetachedLauncher(unittest.TestCase):
    def test_concurrent_launchers_and_pause_state(self):
        import shutil
        import time
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            op = root / "operator"
            op.mkdir()
            shutil.copyfile(Path(__file__).with_name("launch_auto.py"), op / "launch_auto.py")
            (op / "notifier.py").write_text("def notify(*args): pass\n")
            (op / "handoff.py").write_text(
                "import time\nwith open('counter','a') as f: f.write('start\\n')\ntime.sleep(1)\nraise SystemExit(75)\n")
            procs = [subprocess.Popen([sys.executable, "-B", str(op/"launch_auto.py")],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
            for proc in procs:
                proc.communicate(timeout=15)
            self.assertEqual(sorted(p.returncode for p in procs), [0, 1])
            for _ in range(50):
                state = json.loads((root / "audit/orchestrator.json").read_text())
                if state["state"] != "running":
                    break
                time.sleep(.1)
            self.assertEqual(state["state"], "paused_low_quota")
            self.assertEqual((root / "counter").read_text(), "start\n")

    def test_status_retries_but_start_is_not_replayed(self):
        failed = subprocess.CompletedProcess([], 255)
        ok = subprocess.CompletedProcess([], 0)
        with patch.object(h.subprocess, "run", side_effect=[failed,ok,failed]) as ctl, patch.object(h.time,"sleep"):
            self.assertEqual(h.run_panctl("status").returncode, 0)
            self.assertRaises(subprocess.CalledProcessError, h.run_panctl, "start")
            self.assertEqual(ctl.call_count, 3)
