"""Offline CLI and CPU integration tests. No satellite data or GPU needed."""
import contextlib
import hashlib
import io
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run


class Stages(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for change in (patch.object(run, "ROOT", self.root), patch.object(run, "RUNS", self.root / "runs"),
                       patch.dict(os.environ, PAN_DATASET="wv2")):
            change.start()
            self.addCleanup(change.stop)
        del os.environ["PAN_DATASET"]

    def parse(self, options):
        return run.parse_args(("train --run test " + options).split())

    def reject(self, options):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse(options)

    def test_defaults_and_boundaries(self):
        for ds in run.DATASETS:
            a = self.parse("--model tiny" + ("" if ds == "wv2" else " --dataset " + ds))
            self.assertEqual((a.dataset, a.epochs, a.lr, a.eta_min),
                             (ds, 300, 4e-4, 1e-6) if ds == "wv2" else (ds, 300, 5e-4, 1e-7))
        self.assertEqual(self.parse("--model tiny --run gf2/trial").dataset, "gf2")
        for bad in ("--run gf2", "--run gf2/..", "--run ../test", "--run gf2/a/b", "--run /tmp",
                    "--dataset wv3 --run gf2/test", "--dataset wv3 --augmentation d4", "--resume foo"):
            self.reject("--model tiny " + bad)
        os.environ["PAN_DATASET"] = "gf2"
        self.assertEqual(self.parse("--model tiny").dataset, "gf2")
        self.reject("--model tiny --dataset wv3")

    def test_deadline_blocks_only_new_training(self):
        os.environ["PAN_PROPOSAL_END"] = "1"
        self.reject("--model tiny")
        self.assertEqual(run.parse_args(["status"]).command, "status")
        self.assertEqual(run.parse_args(["evaluate", "--run", "old"]).command, "evaluate")

    def test_resume_cap(self):
        parent = self.root / "runs/gf2/main"
        (parent / "checkpoints").mkdir(parents=True)
        (parent / "score").mkdir()
        (parent / "COMPLETE").touch()
        (parent / "checkpoints/bestPSNR.pth").write_bytes(b"fixture")
        config = vars(self.parse("--dataset gf2 --model tiny --augmentation d4"))
        for best, cap in [(250, 20), (298, 2), (300, 0)]:
            for name, obj in {
                "recipe.json": dict(dataset="gf2", model="tiny", recipe=config),
                "status.json": dict(state="complete", epoch=300, best_epoch=best, best_val_psnr_float=47),
                "result.json": dict(checkpoint="bestPSNR.pth", checkpoint_epoch=best),
                "epochs.jsonl": dict(epoch=best, learning_rate=1e-5, val_psnr_float=47),
                "score/inference_manifest.json": dict(checkpoint_epoch=best,
                    checkpoint_sha256=hashlib.sha256(b"fixture").hexdigest()),
            }.items():
                (parent / name).write_text(json.dumps(obj))
            cmd = "--dataset gf2 --resume main"
            self.reject(cmd + f" --resume-epochs {cap + 1}")
            if cap:
                a = self.parse(cmd)
                self.assertEqual((a.lr, a.epochs, a.augmentation), (1e-5, cap, "d4"))
                self.reject(cmd + " --augmentation none")
                self.reject(cmd + " --model other")
            else:
                self.reject(cmd)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs room Python")
    def test_real_newpan_resume(self):
        import numpy as np
        from PIL import Image
        import torch
        from pan_pipeline import Recipe, DatasetSpec, train
        torch.set_num_threads(1)

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.tensor(.01))

            def forward(self, lms, bms, pan):
                return bms + self.bias

        spec = DatasetSpec(self.root / "gf2", 1, 1)
        for i, split in enumerate(("train128", "test128")):
            for band, mode, shape in (("ms", "CMYK", (128, 128, 4)), ("pan", "L", (128, 128))):
                folder = spec.root / split / band
                folder.mkdir(parents=True)
                pixels = np.random.default_rng(i).integers(30, 200, shape, dtype=np.uint8)
                Image.fromarray(pixels, mode).save(folder / "1.tif")
        main, short = [run.run_path(n, "gf2") for n in ("main", "short")]
        # Drive the bias up so the first epoch wins and continuation has two epochs left.
        opts = dict(model_factory=Tiny, training_loss=lambda pred, gt: (pred - 1).square().mean())
        recipe = Recipe(epochs=3, device="cpu", lr=.01, loss="model")
        with contextlib.redirect_stdout(io.StringIO()):
            train(spec, recipe, "tiny", main, **opts)
            a = self.parse("--dataset gf2 --run short --resume main")
            resumed = Recipe(**{k: getattr(a, k) for k in Recipe.__dataclass_fields__})
            result = train(spec, resumed, "tiny", short, resume=a.resume, **opts)
        scores = [json.loads(s) for s in (short / "resume_scores.jsonl").read_text().splitlines()]
        self.assertEqual([s["epoch"] for s in scores], [2, 3])
        for row in scores:
            self.assertEqual(len(row["metrics"]), 6)
            self.assertEqual(row["sha256"], hashlib.sha256((short / row["checkpoint"]).read_bytes()).hexdigest())
        winner = max(scores, key=lambda s: s["metrics"]["psnr"])
        self.assertEqual(result["metrics"], winner["metrics"])
        self.assertEqual((short / "checkpoints/bestPSNR.pth").read_bytes(), (short / winner["checkpoint"]).read_bytes())
        self.assertTrue((short / "score/COMPLETE").exists())
        self.reject("--dataset gf2 --resume short")
        a.resume.write_bytes(b"changed")
        self.reject("--dataset gf2 --resume main")


if __name__ == "__main__":
    unittest.main()
