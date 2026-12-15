#!/usr/bin/env python3
"""Train a WV2, GF2 or WV3 model, score a checkpoint, or read a compact run status."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DATASETS = {"wv2": (760, 80), "gf2": (2712, 200), "wv3": (2150, 200)}


def dataset_spec(dataset: str):
    from pan_pipeline import DatasetSpec
    return DatasetSpec(ROOT / dataset, *DATASETS[dataset])


def runs_root(dataset: str) -> Path:
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset")
    path = RUNS if dataset == "wv2" else RUNS / dataset
    if RUNS.is_symlink() or path.is_symlink():
        raise ValueError("Run roots may not be symlinks")
    return path


def check_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
        raise ValueError("Use a single name of 1–80 letters, digits, underscores, hyphens or dots")


def run_path(name: str, dataset: str = "wv2") -> Path:
    check_name(name)
    if dataset == "wv2" and name in {"gf2", "wv3"}:
        raise ValueError("Reserved satellite directory")
    path = runs_root(dataset) / name
    if path.is_symlink():
        raise ValueError("Run directory may not be a symlink")
    return path


def resume_source(dataset: str, value: str) -> Path:
    if dataset == "wv2":
        raise ValueError("WV2 requires training from scratch")
    if "/" not in value:
        parent = run_path(value, dataset)
    elif value.startswith(dataset + "/") and value.count("/") == 1:
        parent = run_path(value.split("/")[1], dataset)
    else:
        path = (ROOT / value).resolve()
        parent = run_path(path.parent.parent.name, dataset)
        if path != parent / "checkpoints" / "bestPSNR.pth":
            raise ValueError("Resume requires this dataset's runs/<dataset>/<run>/checkpoints/bestPSNR.pth")
    if not (parent / "COMPLETE").is_file():
        raise ValueError(f"Resume requires a completed main run: {parent}")
    return parent


def configure_resume(args: argparse.Namespace) -> None:
    parent = resume_source(args.dataset, args.resume)
    if parent == run_path(args.run, args.dataset):
        raise ValueError("Use a new run name for resume")
    meta = json.loads((parent / "recipe.json").read_text())
    status = json.loads((parent / "status.json").read_text())
    result = json.loads((parent / "result.json").read_text())
    config = meta["recipe"]
    if (meta.get("resume") or meta.get("final_only") or meta.get("dataset") != args.dataset
            or status["state"] != "complete" or status["epoch"] != config["epochs"]
            or result["checkpoint"] != "bestPSNR.pth" or status["best_epoch"] != result["checkpoint_epoch"]):
        raise ValueError("Resume requires a complete, same-dataset main training run")
    if args.model and args.model != meta["model"]:
        raise ValueError("Resume model must match the parent")
    args.model = meta["model"]
    for name in ("batch_size", "seed", "optimizer", "eta_min", "weight_decay", "clip_norm",
                 "augmentation", "loss"):
        if getattr(args, name) not in (None, config[name]):
            raise ValueError(f"Resume must inherit {name} from the main run")
        setattr(args, name, config[name])
    if args.device is None:
        args.device = config["device"]
    best = status["best_epoch"]
    limit = min(20, config["epochs"] - best)
    if limit <= 0:
        raise ValueError("Best checkpoint is already at the main run's epoch limit")
    if args.epochs is not None:
        raise ValueError("Use --resume-epochs for additional epochs, not --epochs")
    args.epochs = args.resume_epochs if args.resume_epochs is not None else limit
    if not 1 <= args.epochs <= limit:
        raise ValueError(f"Resume length must be 1..{limit}")
    records = map(json.loads, (parent / "epochs.jsonl").read_text().splitlines())
    row = next((r for r in records if r["epoch"] == best), None)
    if not row or row.get("val_psnr_float") != status["best_val_psnr_float"]:
        raise ValueError("Missing or inconsistent best epoch in the parent log")
    if args.lr is None:
        args.lr = row["learning_rate"]
    if not math.isfinite(args.lr) or not config["eta_min"] <= args.lr <= config["lr"]:
        raise ValueError("Resume learning rate must be within the main schedule")
    args.eval_every = 1
    path = parent / "checkpoints" / "bestPSNR.pth"
    manifest = json.loads((parent / "score/inference_manifest.json").read_text())
    if (path.resolve() != path or manifest["checkpoint_epoch"] != best
            or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["checkpoint_sha256"]):
        raise ValueError("Parent checkpoint provenance mismatch")
    args.resume = path


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def archive_source(run_dir: Path) -> dict:
    tracked = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    paths = sorted({Path(os.fsdecode(name)) for name in tracked.split(b"\0") if name})
    with tarfile.open(run_dir / "source.tar.gz", "w:gz") as archive:
        for relative in paths:
            candidate = ROOT / relative
            if candidate.is_file() and not candidate.is_symlink() and candidate.resolve().is_relative_to(ROOT):
                archive.add(candidate, arcname=str(relative), recursive=False)
    worktree = git("status", "--porcelain").decode(errors="replace")
    (run_dir / "git-status.txt").write_text(worktree)
    return {"git_commit": git("rev-parse", "HEAD").decode().strip(),
            "git_dirty": bool(worktree), "snapshot": "source.tar.gz"}


def setup_run(name: str, dataset: str) -> Path:
    path = run_path(name, dataset)
    path.mkdir(parents=True)
    return path


def read_status(directory: Path) -> dict:
    path = directory / "status.json"
    if not path.is_file():
        launch = directory.parent / ".launch" / f"{directory.name}.json"
        if not launch.is_file():
            return {"state": "pending"}
        status = json.loads(launch.read_text())
        if status["host"] == socket.gethostname() and not process_alive(status.get("pid")):
            # Recheck after the liveness test, which might have raced a quick completion.
            if path.is_file():
                return json.loads(path.read_text())
            status.update(state="failed", error="Background process exited before training started")
        return status
    status = json.loads(path.read_text())
    if status["state"] in {"starting", "training", "validating", "scoring"}:
        if status.get("host") == socket.gethostname() and not process_alive(status.get("pid")):
            status["state"] = "interrupted"
    return status


def process_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    proc_stat = Path(f"/proc/{pid}/stat")
    try:
        return proc_stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, PermissionError):
        return True


def status_command(args: argparse.Namespace) -> int:
    if args.interval <= 0 or args.timeout <= 0:
        raise ValueError("interval and timeout must be positive")
    if args.run is None:
        for status_file in sorted(runs_root(args.dataset).glob("*/status.json"))[-20:]:
            status = read_status(status_file.parent)
            print(status_file.parent.name, status["state"], "epoch", status.get("epoch", "-"))
        return 0
    directory = run_path(args.run, args.dataset)
    started = time.monotonic()
    previous = None
    while True:
        status = read_status(directory)
        done = status["state"] in {"complete", "failed", "interrupted"}
        rendered = json.dumps({"run": args.run, **status}, ensure_ascii=False, separators=(",", ":"))
        if done or not (args.watch or args.wait) or (args.watch and rendered != previous):
            print(rendered, flush=True)
        if done or not (args.watch or args.wait):
            return int(status["state"] in {"failed", "interrupted"})
        if time.monotonic() - started >= args.timeout:
            print(json.dumps({"run": args.run, "state": "wait_timeout", "latest": status}), flush=True)
            return 124
        previous = rendered
        time.sleep(min(args.interval, max(0, args.timeout - (time.monotonic() - started))))


def train_command(args: argparse.Namespace) -> None:
    from pan_pipeline import Recipe, train, write_json

    if not args.model.isidentifier():
        raise ValueError("Model must be the name of a Python module in models/")
    if args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Use the assigned GPU launcher or set CUDA_VISIBLE_DEVICES to the assigned UUID")
    directory = setup_run(args.run, args.dataset)
    try:
        source = archive_source(directory)
        recipe = Recipe(epochs=args.epochs, batch_size=args.batch_size, workers=args.workers,
                        seed=args.seed, lr=args.lr, eta_min=args.eta_min, weight_decay=args.weight_decay,
                        clip_norm=args.clip_norm, eval_every=args.eval_every, augmentation=args.augmentation,
                        device=args.device, loss=args.loss, optimizer=args.optimizer)
        loss_fn = None
        if args.loss == "model":
            from importlib import import_module
            loss_fn = import_module(f"models.{args.model}").training_loss
        train(dataset_spec(args.dataset), recipe, args.model, directory,
              metadata=source, training_loss=loss_fn, resume=args.resume)
    except (Exception, KeyboardInterrupt) as error:
        path = directory / "status.json"
        if not path.exists():
            write_json(path, {"state": "failed", "error": f"{type(error).__name__}: {error}"})
        raise


def eval_command(args: argparse.Namespace) -> None:
    from pan_pipeline import evaluate, now, write_json

    directory = run_path(args.run, args.dataset)
    run_recipe = directory / "recipe.json"
    status_path = directory / "status.json"
    if run_recipe.is_file():
        recipe = json.loads(run_recipe.read_text())
        if recipe.get("dataset", "wv2") != args.dataset:
            raise ValueError("Dataset mismatch in stored run")
        model_name = args.model or recipe["model"]
        if args.checkpoint in {"best", "last"}:
            basename = "bestPSNR.pth" if args.checkpoint == "best" else "last.pth"
            checkpoint = directory / "checkpoints" / basename
        else:
            checkpoint = Path(args.checkpoint).resolve()
        output = directory / "rescoring" / args.label
        standalone = False
    else:
        if not args.model or args.checkpoint in {"best", "last"}:
            raise ValueError("Standalone scoring requires --model and --checkpoint /path/to/file")
        model_name = args.model
        checkpoint = Path(args.checkpoint).resolve()
        directory = setup_run(args.run, args.dataset)
        output = directory / "score"
        standalone = True
        write_json(status_path, {"state": "scoring", "pid": os.getpid(), "host": socket.gethostname(),
                                 "updated_at": now(), "model": model_name})
    try:
        result = evaluate(dataset_spec(args.dataset), model_name, checkpoint, output, device=args.device)
        if standalone:
            write_json(directory / "result.json", result)
            write_json(status_path, {"state": "complete", "newpan": result["metrics"],
                                     "evaluated_images": result["images"], "updated_at": now()})
            (directory / "COMPLETE").write_text(now() + "\n")
    except (Exception, KeyboardInterrupt) as error:
        if standalone:
            write_json(status_path, {"state": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    print(json.dumps(result["metrics"], indent=2), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", help="Train or resume and score via NewPan")
    trainer.add_argument("--run", required=True)
    trainer.add_argument("--model", help="Required unless inherited from --resume")
    trainer.add_argument("--resume", metavar="MAIN_RUN",
                         help="GF2/WV3 only: completed run name or its bestPSNR.pth, output in a new --run")
    trainer.add_argument("--resume-epochs", type=int, help="Default min(20, parent epochs - best epoch)")
    trainer.add_argument("--epochs", type=int)
    trainer.add_argument("--batch-size", type=int)
    trainer.add_argument("--workers", type=int, default=0,
                         help="Use 0 in an isolated room; decode train pairs once per process")
    trainer.add_argument("--seed", type=int)
    trainer.add_argument("--lr", type=float)
    trainer.add_argument("--eta-min", type=float)
    trainer.add_argument("--weight-decay", type=float)
    trainer.add_argument("--clip-norm", type=float)
    trainer.add_argument("--eval-every", type=int, default=5)
    trainer.add_argument("--optimizer", choices=["adamw", "adam"])
    trainer.add_argument("--loss", choices=["l1", "mse", "charbonnier", "model"])
    trainer.add_argument("--augmentation", choices=["none", "d4"])
    trainer.add_argument("--device", choices=["cuda:0", "cpu"])
    evaluator = commands.add_parser("evaluate", help="Score a known run or an explicit checkpoint")
    evaluator.add_argument("--run", required=True)
    evaluator.add_argument("--model")
    evaluator.add_argument("--checkpoint", default="best")
    evaluator.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0")
    evaluator.add_argument("--label", default="newpan")
    monitor = commands.add_parser("status", help="Read progress without importing PyTorch")
    monitor.add_argument("--run")
    mode = monitor.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="Emit a line when the recorded status changes")
    mode.add_argument("--wait", action="store_true", help="Wait and emit just the final summary")
    monitor.add_argument("--interval", type=float, default=15)
    monitor.add_argument("--timeout", type=float, default=12 * 3600)
    for sub in (trainer, evaluator, monitor):
        sub.add_argument("--dataset", choices=tuple(DATASETS), type=str.lower,
                         help="Default active satellite (WV2 outside rooms). GF2/WV3 use runs/<dataset>/<run>.")
    args = parser.parse_args(argv)
    try:
        if args.run and "/" in args.run:
            prefix, args.run = args.run.split("/", 1)
            if prefix not in ("gf2", "wv3") or args.dataset not in (None, prefix):
                raise ValueError("Only a matching gf2/ or wv3/ prefix is allowed")
            args.dataset = prefix
        args.dataset = args.dataset or os.environ.get("PAN_DATASET", "wv2")
        runs_root(args.dataset)
        if args.run is not None:
            run_path(args.run, args.dataset)
        if args.command == "train":
            deadline = os.environ.get("PAN_PROPOSAL_END")
            if deadline is not None and not time.time() < float(deadline):
                raise ValueError("The proposal window closed. New training is disabled.")
            if os.environ.get("PAN_DATASET", args.dataset) != args.dataset:
                raise ValueError("Training must match the active satellite")
            if args.resume is not None:
                configure_resume(args)
            elif args.resume_epochs is not None:
                raise ValueError("--resume-epochs requires --resume")
            if not args.model or not args.model.isidentifier():
                raise ValueError("Provide --model with the module name")
            wv2 = args.dataset == "wv2"
            defaults = dict(epochs=300, batch_size=4, seed=123, lr=4e-4 if wv2 else 5e-4,
                            eta_min=1e-6 if wv2 else 1e-7, weight_decay=1e-6, clip_norm=1.0,
                            optimizer="adamw", loss="l1", augmentation="none", device="cuda:0")
            for key, value in defaults.items():
                if getattr(args, key) is None:
                    setattr(args, key, value)
            if args.dataset == "wv3" and args.augmentation != "none":
                raise ValueError("WV3 requires --augmentation none")
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    return args


def main() -> int:
    args = parse_args()
    if args.command == "status":
        if (args.wait or args.watch) and not args.run:
            raise ValueError("--wait and --watch require --run")
        return status_command(args)
    if args.command == "evaluate":
        check_name(args.label)
    RUNS.mkdir(exist_ok=True)
    with (RUNS / ".job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This workspace already has an active train or score command.") from None
        if args.command == "train":
            train_command(args)
        else:
            eval_command(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
