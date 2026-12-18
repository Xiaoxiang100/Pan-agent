"""Relay one already-running, local-only room to its original Feishu webhook."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import notifier


def channel():
    cfg = json.loads(notifier.CONFIG_PATH.read_text())
    targets = [c for c in cfg.get("channels", []) if c.get("type") in {"feishu", "lark"}]
    if not cfg.get("enabled") or len(targets) != 1:
        raise ValueError("Expected one enabled Feishu channel")
    ch = targets[0]
    url = urlsplit(ch["url"])
    if url.scheme != "https" or url.hostname != "open.feishu.cn":
        raise ValueError("Unexpected destination")
    return ch


def pending(events, start, delivered):
    inside = False
    for index, line in enumerate(events.splitlines(keepends=True)):
        if not line.endswith("\n"):
            break
        record = json.loads(line)
        if record["event"] == "round_start":
            identity = record["extra"]["clock"]["start"]
            if identity != start and inside:
                return
            inside = identity == start
        if not inside or index in delivered or record.get("deliveries"):
            continue
        yield index, record


def relay(directory, start, target, send, once=False):
    prefix = directory / f"feishu_{int(start)}"
    journal = prefix.with_suffix(".jsonl")
    with prefix.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        sent = set()
        if journal.exists():
            for line in journal.read_text().splitlines():
                item = json.loads(line)
                if item["ok"]:
                    sent.add(item["index"])
        ended = None
        retry_at = {}
        delay = {}
        ch = channel()
        if hashlib.sha256(ch["url"].encode()).hexdigest() != target:
            raise ValueError("Feishu channel changed")
        while True:
            now = time.time()
            state = json.loads((directory / "orchestrator.json").read_text())
            clock = directory / "round.json"
            if clock.exists() and json.loads(clock.read_text())["start"] != start:
                return
            if (state["state"] != "running" or not Path(f'/proc/{state["supervisor_pid"]}').exists()):
                ended = ended or now
            events = (directory / "progress_events.jsonl").read_text()
            for index, record in pending(events, start, sent):
                if retry_at.get(index, 0) > now:
                    continue
                title, body = record["title"], record.get("body") or ""
                if record["event"] == "round_start":
                    title = "【启动补发】" + title
                    body = f"实际启动时间 {record['time_cst']}\n{body}"
                elif record["event"] in ("watchdog_crash", "orchestrator_crash", "session_failed", "run_failed"):
                    # Keep stack traces, credentials and local file paths off the group channel.
                    body = "请查看本轮运行日志。"
                title = f"{directory.name.capitalize()} · {title}"
                current = channel()
                if current["url"] != ch["url"]:
                    raise ValueError("Feishu channel changed")
                ok, note = send(current, title, body)
                result = dict(index=index, event=record["event"], original_time=record["time_cst"],
                              sent_at=notifier.cst_now(), channel="feishu", ok=ok,
                              response=note if note.startswith("HTTP ") and "msg=" not in note else "delivery error")
                with journal.open("a") as log:
                    log.write(json.dumps(result, ensure_ascii=False) + "\n")
                    log.flush()
                    os.fsync(log.fileno())
                print(json.dumps(result, ensure_ascii=False), flush=True)
                if ok:
                    sent.add(index)
                    retry_at.pop(index, None)
                else:
                    delay[index] = min(delay.get(index, 5) * 2, 300)
                    retry_at[index] = time.time() + delay[index]
            if once or (ended and now - ended > (900 if retry_at else 30)):
                return
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", choices=("gemini", "astra"))
    parser.add_argument("start", type=float)
    parser.add_argument("target")
    args = parser.parse_args()
    directory = notifier.BASE / "audit" / "single" / args.agent
    relay(directory, args.start, args.target, notifier._send_channel)


if __name__ == "__main__":
    main()
