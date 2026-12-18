#!/usr/bin/env python3
"""Train a WV2 model, score a checkpoint, or read a compact run status."""
from __future__ import annotations

import argparse
import fcntl
import json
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
DATA = ROOT / "wv2"
LAUNCHES = RUNS / ".launch"


def run_path(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
        raise ValueError("Run name must use 1–80 letters, digits, underscores, hyphens or dots")
    return RUNS / name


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


def setup_run(name: str) -> Path:
    path = run_path(name)
    path.mkdir(parents=True)
    return path


def read_status(directory: Path) -> dict:
    path = directory / "status.json"
    if not path.is_file():
        launch = LAUNCHES / f"{directory.name}.json"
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
        for status_file in sorted(RUNS.glob("*/status.json"))[-20:]:
            status = read_status(status_file.parent)
            print(status_file.parent.name, status["state"], "epoch", status.get("epoch", "-"))
        return 0
    directory = run_path(args.run)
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
    from pan_pipeline import DatasetSpec, Recipe, train, write_json

    if not args.model.isidentifier():
        raise ValueError("Model must be the name of a Python module in models/")
    if args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Use the assigned GPU launcher or set CUDA_VISIBLE_DEVICES to the assigned UUID")
    directory = setup_run(args.run)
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
        train(DatasetSpec(DATA, 760, 80), recipe, args.model, directory,
              metadata=source, training_loss=loss_fn)
    except (Exception, KeyboardInterrupt) as error:
        path = directory / "status.json"
        if not path.exists():
            write_json(path, {"state": "failed", "error": f"{type(error).__name__}: {error}"})
        raise


def eval_command(args: argparse.Namespace) -> None:
    from pan_pipeline import DatasetSpec, evaluate, now, write_json

    directory = run_path(args.run)
    run_recipe = directory / "recipe.json"
    status_path = directory / "status.json"
    if run_recipe.is_file():
        recipe = json.loads(run_recipe.read_text())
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
        directory = setup_run(args.run)
        output = directory / "score"
        standalone = True
        write_json(status_path, {"state": "scoring", "pid": os.getpid(), "host": socket.gethostname(),
                                 "updated_at": now(), "model": model_name})
    try:
        result = evaluate(DatasetSpec(DATA, 760, 80), model_name, checkpoint, output, device=args.device)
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
    trainer = commands.add_parser("train", help="Train from scratch and score via NewPan")
    trainer.add_argument("--run", required=True)
    trainer.add_argument("--model", required=True)
    trainer.add_argument("--epochs", type=int, default=300)
    trainer.add_argument("--batch-size", type=int, default=4)
    trainer.add_argument("--workers", type=int, default=0,
                         help="Use 0 in an isolated room; decode train pairs once per process")
    trainer.add_argument("--seed", type=int, default=123)
    trainer.add_argument("--lr", type=float, default=4e-4)
    trainer.add_argument("--eta-min", type=float, default=1e-6)
    trainer.add_argument("--weight-decay", type=float, default=1e-6)
    trainer.add_argument("--clip-norm", type=float, default=1.0)
    trainer.add_argument("--eval-every", type=int, default=5)
    trainer.add_argument("--optimizer", choices=["adamw", "adam"], default="adamw")
    trainer.add_argument("--loss", choices=["l1", "mse", "charbonnier", "model"], default="l1")
    trainer.add_argument("--augmentation", choices=["none", "d4"], default="none")
    trainer.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0")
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
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    if args.command == "status":
        if (args.wait or args.watch) and not args.run:
            raise ValueError("--wait and --watch require --run")
        return status_command(args)
    if args.command == "evaluate":
        run_path(args.label)  # Apply the same strict path component validation.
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
