#!/usr/bin/env python3
"""Print verified NewPan results and the path and digest of the chosen weights."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent.parent / "work" / "astra"
REVISION = "820b16f04eda4ba73ad9a581dcf82224bae51eb4"
MODEL_TREE = "7c0527c1b81a466b0be201ba464dc269f19f5ef1"
METRICS = ("psnr", "ssim", "sam_rad", "ergas", "scc", "q")
EXPECTED_IMAGES = {"wv2": 80, "gf2": 200, "wv3": 200}
TARGET = {"wv2": 42.6, "gf2": 48.0, "wv3": 31.4}
MODEL = "tide_orbit8_scene"
PARAMETERS = 142_644


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_checkpoint(dataset, directory, weight, manifest_file):
    recipe = read_json(directory / "recipe.json")
    result = read_json(directory / "result.json")
    manifest = read_json(manifest_file)

    assert recipe["model"] == manifest["model"] == MODEL
    assert recipe["dataset"] == dataset
    assert recipe["parameter_count"] == result["parameters"] == PARAMETERS
    assert recipe["recipe"]["augmentation"] == "none"
    assert recipe["recipe"]["loss"] == "model"
    assert recipe["data"]["test_order_sha256"] == manifest["split_order_sha256"]
    assert result["images"] == manifest["images"] == EXPECTED_IMAGES[dataset]
    assert set(result["metrics"]) == set(METRICS)
    assert all(math.isfinite(value) for value in result["metrics"].values())
    assert manifest["checkpoint_epoch"] == result["checkpoint_epoch"]
    weight_hash = digest(weight)
    assert weight_hash == manifest["checkpoint_sha256"]

    return {
        "dataset": dataset,
        "model": MODEL,
        "parameters": PARAMETERS,
        "target_psnr": TARGET[dataset],
        "meets_target": result["metrics"]["psnr"] >= TARGET[dataset],
        "weight_path": str(weight),
        "weight_sha256": weight_hash,
        "run": directory.name,
        "epoch": result["checkpoint_epoch"],
        "images": result["images"],
        "metrics": result["metrics"],
    }


def verify_main_recipe(dataset, directory):
    baseline_path = "w23-orbit8-mix" if dataset == "wv2" else "gf2/main300"
    recipe = read_json(directory / "recipe.json")
    baseline = read_json(ORIGINAL / "runs" / baseline_path / "recipe.json")
    assert recipe["recipe"] == baseline["recipe"]
    assert recipe["resume"] is None
    assert {k: v for k, v in recipe["data"].items() if k != "root"} == {
        k: v for k, v in baseline["data"].items() if k != "root"
    }
    assert {k: v for k, v in recipe["software"].items() if k != "python_executable"} == {
        k: v for k, v in baseline["software"].items() if k != "python_executable"
    }


def verify_run(dataset, directory):
    assert (directory / "COMPLETE").is_file()
    status = read_json(directory / "status.json")
    assert status["state"] == "complete"
    source = read_json(directory / "recipe.json")["source"]
    assert source["git_commit"] == REVISION and not source["git_dirty"]
    manifest_dir = directory / "score"
    result = verify_checkpoint(
        dataset, directory, directory / "checkpoints" / "bestPSNR.pth",
        manifest_dir / "inference_manifest.json",
    )
    if directory.name == "scene_short20":
        expected = directory / "epoch_scores" / f"epoch_{result['epoch']:04d}"
        assert manifest_dir.resolve() == expected.resolve()
    score = read_json(manifest_dir / "newpan_metrics.json")
    assert score["metrics"] == result["metrics"]
    assert score["images"] == result["images"]
    assert status["newpan"] == result["metrics"]
    return result


def verify_dataset(dataset):
    if dataset == "wv3":
        directory = ROOT / "reference" / "wv3"
        return verify_checkpoint(dataset, directory, directory / "bestPSNR.pth",
                                 directory / "inference_manifest.json")

    repo = ROOT / ("repo" if dataset == "wv2" else "repo_gf2")
    git = ["git", "-C", str(repo)]
    assert subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == REVISION
    assert subprocess.check_output(git + ["rev-parse", "HEAD:models"], text=True).strip() == MODEL_TREE
    assert not subprocess.check_output(git + ["status", "--porcelain"], text=True)
    assert (ROOT / f"{dataset}.exit_code").read_text().strip() == "0"
    run_root = repo / ("runs" if dataset == "wv2" else "runs/gf2")
    main = run_root / "scene_300"
    verify_main_recipe(dataset, main)
    result = verify_run(dataset, main)
    if dataset == "gf2" and result["epoch"] < 300:
        short = run_root / "scene_short20"
        resumed = verify_run(dataset, short)
        scores = [json.loads(line) for line in (short / "resume_scores.jsonl").read_text().splitlines()]
        expected_epochs = list(range(result["epoch"] + 1, min(301, result["epoch"] + 21)))
        assert [score["epoch"] for score in scores] == expected_epochs
        assert all(score["images"] == EXPECTED_IMAGES[dataset] for score in scores)
        best = max(scores, key=lambda score: score["metrics"]["psnr"])
        assert best["sha256"] == resumed["weight_sha256"]
        assert best["metrics"] == resumed["metrics"]
        result = max((result, resumed), key=lambda item: item["metrics"]["psnr"])
    return result


if __name__ == "__main__":
    datasets = sys.argv[1:] or tuple(EXPECTED_IMAGES)
    print(json.dumps([verify_dataset(dataset) for dataset in datasets], indent=2))
