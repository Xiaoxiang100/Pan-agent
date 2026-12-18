#!/usr/bin/env python3
"""Start one detached training run. Accepts the options of run.py train."""
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import subprocess
import sys

from run import parse_args, run_path


def main() -> int:
    options = sys.argv[1:]
    args = parse_args(["train", *options])
    directory = run_path(args.run, args.dataset)
    launches = directory.parent / ".launch"
    if directory.exists():
        raise SystemExit(f"Run already exists: {args.run}")
    launches.mkdir(parents=True, exist_ok=True)

    # Exclusive creation reserves the name across simultaneous launch attempts.
    log_path = launches / f"{args.run}.log"
    try:
        log = log_path.open("xb", buffering=0)
    except FileExistsError:
        raise SystemExit(f"Launch name already exists: {args.run}") from None
    script = Path(__file__).with_name("run.py").resolve()
    with log:
        process = subprocess.Popen([sys.executable, "-u", str(script), "train", *options],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, cwd=script.parent)
    state = {"state": "starting", "pid": process.pid, "host": socket.gethostname(),
             "dataset": args.dataset, "model": args.model, "epochs": args.epochs,
             "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "launch_log": str(log_path.relative_to(script.parent))}
    path = launches / f"{args.run}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False) + "\n")
    temporary.replace(path)
    print(json.dumps({"run": args.run, **state}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
