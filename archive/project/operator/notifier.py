#!/usr/bin/env python3
"""Lightweight milestone progress notifier & live PROGRESS.md writer for auto_research.

Supports:
  - Always-on local live board: auto_research/PROGRESS.md + audit/progress_events.jsonl
  - Optional real-time push configured in operator/notify.json (or env PAN_NOTIFY_URL / PAN_NOTIFY_TYPE):
      feishu | wecom | dingtalk | kim | telegram | bark | ntfy | generic_webhook
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sys
from urllib.parse import quote, urlsplit
import urllib.request

BASE = Path(__file__).resolve().parents[1]
OPERATOR = BASE / "operator"
AUDIT = BASE / "audit"
SCOPE = os.environ.get("PAN_ROOM_SCOPE", "")
if SCOPE:
    if SCOPE not in ("astra", "gemini"):
        raise SystemExit("Invalid single room")
    AUDIT = AUDIT / "single" / SCOPE
CONFIG_PATH = OPERATOR / "notify.json"
PROGRESS_MD = BASE / (f"PROGRESS-{SCOPE}.md" if SCOPE else "PROGRESS.md")
EVENTS_LOG = AUDIT / "progress_events.jsonl"

CST = timezone(timedelta(hours=8))


def cst_now() -> str:
    return datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S CST")


def load_config() -> dict:
    if os.environ.get("PAN_LOCAL_ONLY") == "1":
        return {"enabled": False, "channels": []}
    if CONFIG_PATH.is_file():
        try:
            return json.loads(CONFIG_PATH.read_text())
        except (OSError, ValueError):
            pass
    url = os.environ.get("PAN_NOTIFY_URL", "").strip()
    if url:
        return {
            "enabled": True,
            "channels": [{
                "type": os.environ.get("PAN_NOTIFY_TYPE", "generic_webhook").strip(),
                "url": url,
                "bot_token": os.environ.get("PAN_TELEGRAM_BOT_TOKEN", ""),
                "chat_id": os.environ.get("PAN_TELEGRAM_CHAT_ID", ""),
            }],
        }
    return {"enabled": False, "channels": []}


def _make_opener(url: str) -> urllib.request.OpenerDirector:
    host = (urlsplit(url).hostname or "").lower()
    no_proxy = host in {"127.0.0.1", "localhost"} or host.endswith((".corp.kuaishou.com", ".internal", ".local"))
    if no_proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or "http://127.0.0.1:7890"
    proxies = {"https": proxy, "http": proxy} if proxy else {}
    return urllib.request.build_opener(urllib.request.ProxyHandler(proxies))


def _send_channel(ch: dict, title: str, body: str) -> tuple[bool, str]:
    ctype = (ch.get("type") or "generic_webhook").lower()
    text = f"【Pan-agent】{title}" + (f"\n{body}" if body else "")
    try:
        if ctype == "ntfy":
            url = ch["url"].rstrip("/")
            req = urllib.request.Request(
                url,
                data=body.encode("utf-8"),
                headers={"Title": f"Pan-agent: {title}".encode("utf-8"), "Content-Type": "text/plain; charset=utf-8"},
                method="POST",
            )
        elif ctype == "bark":
            base = ch["url"].rstrip("/")
            url = f"{base}/{quote(f'Pan-agent | {title}', safe='')}/{quote(body, safe='')}"
            req = urllib.request.Request(url, method="GET")
        elif ctype == "telegram":
            token = ch["bot_token"]
            chat_id = ch["chat_id"]
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            payload = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        elif ctype in {"feishu", "lark"}:
            url = ch["url"]
            payload = json.dumps({"msg_type": "text", "content": {"text": text}}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        elif ctype in {"wecom", "dingtalk", "kim"}:
            url = ch["url"]
            payload = json.dumps({"msgtype": "text", "text": {"content": text}}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        else:
            url = ch["url"]
            payload = json.dumps({"title": title, "body": body, "text": text, "timestamp": cst_now()}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")

        opener = _make_opener(url)
        with opener.open(req, timeout=10) as resp:
            raw = resp.read(2048).decode("utf-8", errors="replace").strip()
            http_ok = 200 <= resp.status < 300
            if http_ok and ctype in {"feishu", "lark", "wecom", "dingtalk", "kim"} and raw.startswith("{"):
                try:
                    j = json.loads(raw)
                    code = j.get("code", j.get("errcode", j.get("StatusCode", 0)))
                    if code not in (0, None):
                        return False, f"HTTP {resp.status} api_code={code} msg={j.get('msg') or j.get('errmsg')}"
                except ValueError:
                    pass
            return http_ok, f"HTTP {resp.status}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def notify(event: str, title: str, body: str, extra: dict | None = None) -> dict:
    record = {
        "time_cst": cst_now(),
        "event": event,
        "title": title,
        "body": body,
        "extra": extra or {},
        "deliveries": [],
    }
    try:
        cfg = load_config()
        if cfg.get("enabled"):
            for ch in cfg.get("channels", []):
                ok, detail = _send_channel(ch, title, body)
                record["deliveries"].append({"type": ch.get("type"), "ok": ok, "detail": detail})
    except Exception:
        logging.exception("Notification delivery failed: %s", event)
    try:
        AUDIT.mkdir(parents=True, exist_ok=True)
        with EVENTS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except (OSError, ValueError, TypeError):
        logging.exception("Failed to persist event: %s", event)
    return record


def write_progress_board(snapshot: dict) -> None:
    lines = [
        "# Pan-agent 实时实验进度看板",
        "",
        f"- **最后更新**：{cst_now()}",
        f"- **当前阶段 / 轮次**：`{snapshot.get('stage', '-')}` / `Round {snapshot.get('round', '-')}`",
        f"- **时钟状态**：`{snapshot.get('clock_phase', '-')}`"
        + (f"（提案截止 `{snapshot.get('proposal_end_cst', '-')}`，宽限硬停 `{snapshot.get('hard_end_cst', '-')}`）"
           if snapshot.get("proposal_end_cst") else ""),
    ]
    quota = snapshot.get("agy_quota")
    if isinstance(quota, dict):
        lines.append(
            f"- **AGY (Gemini) 配额**：周余量 **`{quota.get('weekly_remaining_pct', '?')}%`**"
            f"（阈值 `{quota.get('min_required_pct', 2.0)}%`，重置 `{quota.get('weekly_reset_cst', '-')}`）；"
            f"5h 余量 `{quota.get('five_hour_remaining_pct', '?')}%`"
        )
    if snapshot.get("decision"):
        lines.append(f"- **当前编排决策**：`{snapshot['decision']}`")

    lines.extend([
        "",
        "## 房间实时状态",
        "",
        "| 参与方 | 当前运行 / 轮次 | 已完成实验数 | 历史最佳 NewPan PSNR | 最佳运行 / 模型 | FINAL.md / 阶段标签 |",
        "|---|---|---:|---:|---|---|",
    ])
    for agent, info in snapshot.get("rooms", {}).items():
        active = info.get("active_runs") or []
        active_str = ", ".join(f"{r['run']} ({r['state']} ep {r.get('epoch', '-')})" for r in active) if active else "空闲"
        if snapshot.get("clock_phase") == "finished":
            # A failed last write can leave an archived run marked as training.
            active_str = "已收卷"
        best = info.get("best_run")
        best_psnr = f"**{best['psnr']:.4f} dB**" if best else "—"
        best_meta = f"`{best['run']}` / `{best['model']}`" if best else "—"
        final_flag = f"{'✅' if info.get('final_md_exists') else '—'} / {'✅' if info.get('expected_tag_sha') else '—'}"
        lines.append(f"| `{agent}` | {active_str} | {info.get('completed_runs_count', 0)} | {best_psnr} | {best_meta} | {final_flag} |")

    recent = snapshot.get("recent_events") or []
    if recent:
        lines.extend(["", "## 最近里程碑", ""])
        for item in recent[-10:]:
            body = (item.get("body") or "").strip()
            detail = f"：{body.splitlines()[0]}" if body else ""
            lines.append(f"- `{item['time_cst']}` **{item['title']}**{detail}")

    tmp = PROGRESS_MD.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(PROGRESS_MD)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Send a test notification using operator/notify.json")
    parser.add_argument("--title", default="通知通道连通测试")
    parser.add_argument("--body", default="Pan-agent 自动进度推送已连通，有新进展时将自动通知你。")
    args = parser.parse_args()
    if args.test:
        res = notify("test", args.title, args.body)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
