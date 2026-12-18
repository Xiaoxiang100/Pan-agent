"""Offline regression tests. No model, GPU, network or real round is used."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import handoff
import notifier


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.board = self.root / "PROGRESS.md"
        self.enterContext(patch.object(notifier, "PROGRESS_MD", self.board))

    def test_title_only_and_multiline_notifications(self):
        events = [dict(time_cst="now", title="score", body=value)
                  for value in ("", None, "  ", "line 1\nline 2")]
        events.append(dict(time_cst="now", title="draining"))
        notifier.write_progress_board({"recent_events": events})
        text = self.board.read_text()
        self.assertEqual(text.count("**score**\n"), 3)
        self.assertIn("**draining**\n", text)
        self.assertIn("**score**：line 1\n", text)
        self.assertNotIn("line 2", text)

    def test_refresh_recovers_after_write_failure(self):
        with patch.object(notifier, "PROGRESS_MD", self.root / "missing" / "board.md"):
            with self.assertLogs(level="ERROR"):
                handoff.update_progress_board({"clock_phase": "running"})
        handoff.update_progress_board({"clock_phase": "running"})
        self.assertTrue(self.board.is_file())

    def test_finished_board_does_not_report_stale_training(self):
        rooms = {"astra": {"active_runs": [{"run": "w24", "state": "training", "epoch": 62}]}}
        notifier.write_progress_board({"clock_phase": "running", "rooms": rooms})
        self.assertIn("w24 (training ep 62)", self.board.read_text())
        notifier.write_progress_board({"clock_phase": "finished", "rooms": rooms})
        self.assertIn("已收卷", self.board.read_text())
        self.assertNotIn("training", self.board.read_text())

    def test_round_two_starts_even_if_board_raises(self):
        room = dict(best_run={"model": "tiny", "psnr": 40.0}, matches_operator_template=True,
                    final_md_exists=True, research_md_exists=True, tag_matches_submission=True)
        result = subprocess.CompletedProcess([], 0, '{"archived":true,"start":1,"hard_end":2}', "")

        def session(agent, *args, results, **kw):
            results[agent] = {"returncode": 0, "session_id": f"{agent}-{args[1].name}"}

        passed = dict(room, best_run={"model": "tiny", "psnr": 43.0})
        with (
            patch.object(handoff, "AUDIT", self.root),
            patch.object(handoff, "MIN_ROUND_INTERVAL_SEC", 0),
            patch.object(handoff, "check_stage_prereqs"),
            patch.object(handoff, "run_panctl", return_value=result) as ctl,
            patch.object(handoff, "preflight_clients", return_value={"astra":"", "gemini":""}),
            patch.object(handoff, "start_progress_watcher"),
            patch.object(handoff, "run_single_session", side_effect=session),
            patch.object(handoff, "audit_room", side_effect=[room, room, passed, passed]),
            patch.object(handoff, "query_model_router",
                         return_value={"ok": False, "action": None, "error": "offline_stub"}),
            patch.object(handoff, "notify", return_value={}),
            patch.object(handoff, "write_progress_board", side_effect=IndexError),
            patch.object(sys, "argv", ["handoff.py", "run", "--ignore-quota-check", "--single-stage"]),
            self.assertLogs(level="ERROR"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(handoff.main(), 0)
        self.assertEqual([c.args[4] for c in ctl.call_args_list if c.args[0] == "start"],
                         ["1", "2"])
        reports = sorted((self.root / "handoff").glob("*_summary.json"))
        self.assertEqual([json.loads(p.read_text())["handoff_decision"] for p in reports],
                         ["auto_handoff_next_round", "target_reached_all"])


if __name__ == "__main__":
    unittest.main()
