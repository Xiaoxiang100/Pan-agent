"""Stage routing regressions. No active rooms, model clients or GPU required."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import handoff
import round as clock


class StageRouting(unittest.TestCase):
    def test_clocks_match(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(handoff, "AUDIT", Path(tmp.name)))
        for stage, hours in (("stage1_wv2", 11), ("stage2_gf2", 24), ("stage3_wv3", 24)):
            for opts, expected in (([], hours), (["--hours", "2"], 2)):
                args = ["--stage", stage, *opts]
                self.assertEqual(clock.parse_start_args(args).hours, expected)
                with patch.object(sys, "argv", ["handoff.py", "run", *args]), patch.object(handoff, "cmd_run") as run:
                    handoff.main()
                    self.assertEqual(run.call_args.args[0].hours, expected)

    def test_missing_satellite_never_uses_wv2(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(handoff, "BASE", Path(temp)), \
                patch.object(handoff, "AUDIT", Path(temp) / "audit"), \
                patch.object(handoff.subprocess, "check_output", return_value=""):
            repo = Path(temp) / "rooms/astra/work/astra"
            run = repo / "runs/wv2_baseline"
            run.mkdir(parents=True)
            (run / "status.json").write_text(json.dumps({"state": "complete"}))
            (run / "result.json").write_text(json.dumps({"metrics": {"psnr": 43.0}}))
            self.assertIsNone(handoff.audit_room("astra", "stage1_wv2")["best_run"])
            (run / "COMPLETE").touch()
            (run / "score").mkdir()
            (run / "score/COMPLETE").touch()
            (run / "checkpoints").mkdir()
            (run / "checkpoints/bestPSNR.pth").touch()
            metrics = dict(psnr=43., ssim=.9, scc=.9, sam_rad=.02, ergas=.8, q=.8)
            (run / "status.json").write_text(json.dumps(dict(state="complete", best_epoch=15, newpan=metrics)))
            (run / "result.json").write_text(json.dumps(dict(metrics=metrics, images=80,
                                                            checkpoint="bestPSNR.pth", checkpoint_epoch=15)))
            self.assertEqual(handoff.audit_room("astra", "stage1_wv2")["best_run"]["psnr"], 43.0)
            for stage in ("stage2_gf2", "stage3_wv3"):
                self.assertIsNone(handoff.audit_room("astra", stage)["best_run"])
                current = repo / "runs" / stage.split("_")[1] / "first"
                current.mkdir(parents=True)
                (current / "status.json").write_text(json.dumps({"state": "training"}))
                audit = handoff.audit_room("astra", stage)
                self.assertEqual(audit["active_runs"][0]["run"], "first")
                self.assertEqual(audit["completed_runs_count"], 0)
            clock_path = Path(temp) / "rooms/astra/etc/round.json"
            clock_path.parent.mkdir()
            clock_path.write_text(json.dumps({"status": "running", "start": current.stat().st_mtime + 60}))
            audit = handoff.audit_room("astra", "stage3_wv3")
            self.assertFalse(audit["active_runs"])
            self.assertEqual(audit["failed_runs"][0]["state"], "interrupted")
            self.assertEqual(json.loads((current / "status.json").read_text())["state"], "training")

    def test_valid_score_enforces_param_budget_and_wv3_no_aug(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "exp01"
            (run / "score").mkdir(parents=True)
            (run / "checkpoints").mkdir()
            (run / "COMPLETE").touch()
            (run / "score/COMPLETE").touch()
            (run / "checkpoints/bestPSNR.pth").touch()
            metrics = dict(psnr=43.0, ssim=.9, scc=.9, sam_rad=.02, ergas=.8, q=.8)
            st = dict(state="complete", dataset="wv3", best_epoch=10, parameters=1_499_999, newpan=metrics)
            res = dict(metrics=metrics, images=200, checkpoint="bestPSNR.pth",
                       checkpoint_epoch=10, parameters=1_499_999)
            (run / "result.json").write_text(json.dumps(res))
            (run / "recipe.json").write_text(json.dumps({"parameter_count": 1_499_999,
                                                         "recipe": {"augmentation": "none"}}))
            self.assertEqual(handoff.valid_score(run, st, "wv3")["psnr"], 43.0)

            # Over 1.5M parameter budget must be rejected.
            (run / "recipe.json").write_text(json.dumps({"parameter_count": 1_500_000,
                                                         "recipe": {"augmentation": "none"}}))
            res["parameters"] = st["parameters"] = 1_500_000
            (run / "result.json").write_text(json.dumps(res))
            self.assertIsNone(handoff.valid_score(run, st, "wv3"))

            # WV3 with augmentation != none must be rejected.
            res["parameters"] = st["parameters"] = 200_000
            (run / "result.json").write_text(json.dumps(res))
            (run / "recipe.json").write_text(json.dumps({"parameter_count": 200_000,
                                                         "recipe": {"augmentation": "d4"}}))
            self.assertIsNone(handoff.valid_score(run, st, "wv3"))

    def test_parse_router_decision_formats(self):
        self.assertEqual(
            handoff.parse_router_decision('{"action": "stage2_gf2", "reason": "WV2 passed 42.6"}'),
            {"action": "stage2_gf2", "reason": "WV2 passed 42.6"},
        )
        fenced = '思考完毕：\n```json\n{"action": "stage1_wv2", "reason": "L3 rollback"}\n```'
        self.assertEqual(
            handoff.parse_router_decision(fenced),
            {"action": "stage1_wv2", "reason": "L3 rollback"},
        )
        self.assertIsNone(handoff.parse_router_decision('{"action": "invalid_stage", "reason": "bad"}'))
        self.assertIsNone(handoff.parse_router_decision("plain text without json"))

    def test_guardrail_blocks_premature_jump_and_allows_stay_and_rollback(self):
        import argparse
        args = argparse.Namespace(single_stage=False)
        wv2 = handoff.RoundPlan("stage1_wv2", 1, 11.0)
        gf2 = handoff.RoundPlan("stage2_gf2", 1, 24.0)
        wv3 = handoff.RoundPlan("stage3_wv3", 1, 24.0)

        # Below target: forward jump & done are blocked, stay & rollback are allowed.
        self.assertEqual(handoff.apply_routing_guardrail(args, wv2, False, "stage2_gf2"),
                         ("stage1_wv2", "blocked_premature_advance_below_target"))
        self.assertEqual(handoff.apply_routing_guardrail(args, gf2, False, "done"),
                         ("stage2_gf2", "blocked_premature_advance_below_target"))
        self.assertEqual(handoff.apply_routing_guardrail(args, gf2, False, "stage2_gf2"), ("stage2_gf2", None))
        self.assertEqual(handoff.apply_routing_guardrail(args, gf2, False, "stage1_wv2"), ("stage1_wv2", None))
        self.assertEqual(handoff.apply_routing_guardrail(args, wv3, False, "stage1_wv2"), ("stage1_wv2", None))

        # Above target: advance, stay-to-polish, rollback allowed; stage-skip & early done blocked.
        self.assertEqual(handoff.apply_routing_guardrail(args, wv2, True, "stage2_gf2"), ("stage2_gf2", None))
        self.assertEqual(handoff.apply_routing_guardrail(args, wv2, True, "stage1_wv2"), ("stage1_wv2", None))
        self.assertEqual(handoff.apply_routing_guardrail(args, wv2, True, "stage3_wv3"),
                         ("stage2_gf2", "blocked_stage_skip"))
        self.assertEqual(handoff.apply_routing_guardrail(args, wv2, True, "done"),
                         ("stage2_gf2", "blocked_premature_done_before_final_stage"))
        self.assertEqual(handoff.apply_routing_guardrail(args, wv3, True, "done"), ("done", None))
        self.assertEqual(handoff.apply_routing_guardrail(args, gf2, True, "stage1_wv2"), ("stage1_wv2", None))

    def test_audit_room_cycle_cutoff_isolates_post_rollback_runs(self):
        import os
        with tempfile.TemporaryDirectory() as temp, patch.object(handoff, "BASE", Path(temp)), \
                patch.object(handoff, "AUDIT", Path(temp) / "audit"), \
                patch.object(handoff.subprocess, "check_output", return_value=""):
            repo = Path(temp) / "rooms/astra/work/astra"
            for rname, psnr, mtime in (("old_pre_rb", 42.9, 1000.0), ("new_post_rb", 42.4, 2000.0)):
                run = repo / "runs" / rname
                (run / "score").mkdir(parents=True)
                (run / "checkpoints").mkdir()
                (run / "COMPLETE").touch()
                (run / "score/COMPLETE").touch()
                (run / "checkpoints/bestPSNR.pth").touch()
                os.utime(run / "COMPLETE", (mtime, mtime))
                metrics = dict(psnr=psnr, ssim=.9, scc=.9, sam_rad=.02, ergas=.8, q=.8)
                (run / "status.json").write_text(json.dumps(dict(state="complete", best_epoch=15, newpan=metrics)))
                (run / "result.json").write_text(json.dumps(dict(metrics=metrics, images=80,
                                                                checkpoint="bestPSNR.pth", checkpoint_epoch=15)))
            audit = handoff.audit_room("astra", "stage1_wv2", min_complete_mtime=1500.0)
            self.assertEqual(audit["best_run"]["run"], "old_pre_rb")
            self.assertEqual(audit["cycle_best_run"]["run"], "new_post_rb")
            self.assertEqual(audit["cycle_best_run"]["psnr"], 42.4)
            self.assertEqual(handoff.effective_best_run(audit)["run"], "new_post_rb")

    def test_router_prompt_respects_byte_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp) / "repo"
            repo.mkdir()
            (repo / "AGENTS.md").write_text("A" * 50_000)
            (repo / "FINAL.md").write_text("F" * 80_000)
            plan = handoff.RoundPlan("stage1_wv2", 2, 11.0)
            audit = {"repo": str(repo), "best_run": {"model": "m", "psnr": 42.5, "parameters": 100_000}}
            prompt = handoff.build_router_prompt("gemini", plan, audit, wv2_target=42.6)
            self.assertLessEqual(len(prompt.encode("utf-8")), handoff.ROUTER_MAX_BYTES)
            self.assertIn("决策输出要求", prompt)
