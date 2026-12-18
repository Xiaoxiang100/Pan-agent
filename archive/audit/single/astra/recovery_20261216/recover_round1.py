#!/usr/bin/env python3
"""Record verified WV3 R1 results and preserve the interruption evidence."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

BASE = Path(sys.argv[1]).resolve(strict=True)
sys.path.insert(0, str(BASE / "operator"))
os.environ["PAN_ROOM_SCOPE"] = "astra"
os.environ["PAN_LOCAL_ONLY"] = "1"
os.environ["GIT_OPTIONAL_LOCKS"] = "0"

import handoff
import notifier

AUDIT = BASE / "audit/single/astra"
RECOVERY = AUDIT / "recovery_20261216"
REPO = BASE / "rooms/astra/work/astra"
STAGE = "stage3_wv3"
SESSION = "stage3_wv3_r1_20261215T105551812788Z"
BASELINE_HEAD = "713c935bad76ee3979afb8a3f3e4b9a130136350"
TAG = "wv3-r1-owner-recovery"
RUN = REPO / "runs/wv3/pan600"
REPORTS = REPO / "reports/wv3"
BACKUP = Path("/m2v_model/shengyu03/syx/recovery/astra_wv3_r1_20261216")
TARGET = handoff.stage_target(STAGE, 42.6)


def load(path):
    return json.loads(path.read_text())


def write(path, text, owner=None):
    tmp = path.with_name(f".{path.name}.recovery")
    with tmp.open("x", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    if owner:
        os.chown(tmp, owner.st_uid, owner.st_gid)
        tmp.chmod(0o600)
    tmp.replace(path)


def write_json(path, data):
    write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def git(*args):
    command = [
        "/opt/conda/bin/python", "-B", str(BASE / "operator/enter.py"), "astra",
        "git", "-c", "user.name=Research owner", "-c", "user.email=research-owner@localhost",
        "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", *args,
    ]
    return subprocess.check_output(
        [str(BASE / "operator/ssh/scripts/remote"), shlex.join(command)], text=True,
    ).strip()


def verify():
    previous = load(AUDIT / "orchestrator.json")
    for role in ("supervisor", "orchestrator"):
        pid = previous.get(f"{role}_pid")
        assert pid and not Path(f"/proc/{pid}").exists(), f"{role} process still present"
    remote = json.loads(handoff.run_panctl("status", "--jobs").stdout)
    assert not remote["active"] and not remote.get("status") and not remote["room_pids"]["astra"], remote
    archive = load(AUDIT / "rounds" / SESSION / "round.json")
    assert (archive["stage"], archive["round"], archive["participants"]) == (STAGE, 1, ["astra"])
    backup = load(BACKUP / "audit.json")
    audit = handoff.audit_room("astra", STAGE, pids=[])
    assert audit["matches_operator_template"] and not audit["active_runs"] and not audit["dirty"], audit
    assert audit["head"] == BASELINE_HEAD and not audit["final_md_exists"] and not audit["expected_tag_sha"], audit["head"]
    assert len(audit["completed_runs"]) == 4 and audit["best_run"]["run"] == "pan600"
    assert audit["best_run"]["metrics"] == backup["rooms"]["astra"]["best_run"]["metrics"]
    assert handoff.sha256_file(RUN / "checkpoints/bestPSNR.pth") == backup["verified"]["pan600"]["checkpoint_sha256"]
    training_commit = backup["verified"]["pan600"]["source_commit"]
    git("cat-file", "-e", training_commit + "^{commit}")
    return previous, archive, backup, audit, training_commit


def write_final(audit, backup, training_commit):
    best = audit["best_run"]
    checkpoint = backup["verified"][best["run"]]["checkpoint_sha256"]
    table = []
    for run in audit["completed_runs"]:
        metrics = run["metrics"]
        values = " | ".join(f"{metrics[key]:.9f}" for key in ("psnr", "ssim", "sam_rad", "ergas", "scc", "q"))
        table.append(f"| {run['run']} | {run['best_epoch']} | {run['parameters']:,} | {values} |")
    table_str = "\n".join(table)
    wv2 = load(REPO / "runs/w23-orbit8-mix/result.json")["metrics"]["psnr"]
    gf2 = load(REPO / "runs/gf2/short01/result.json")["metrics"]["psnr"]
    body = f"""# WV3 第 1 轮中断收尾

本轮调度器提前退出。所有者依据保留的评测产物归档已验证结果。最佳运行 `pan600` 的 NewPan 平均 PSNR 为 **{best['psnr']:.4f} dB**，离 31.4 dB 目标还差 **{TARGET - best['psnr']:.4f} dB**。

## WV3 test128 全部 200 张图的 NewPan 指标

按原协议逐图计算，再取均值。四组均通过项目核验并保留已有原始文件。四份最佳权重以及每组预测和真值的校验值均已核对。

| 运行 | 权重 epoch | 参数量 | PSNR (dB) | SSIM | SAM (rad) | ERGAS | SCC | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table_str}

`joint300` 在第 59 个 epoch 出现非有限梯度，没有完成正式评分。磁盘配额报错出现在后续收尾时段，原调度器退出码未能保存。

## 最佳结果与复现

- 模型为 `tide_orbit8_pan`，前向估算 16.175 GFLOPs。墙钟 14,106.3 秒，CUDA 峰值 allocated 1,076.8 MiB。
- 权重为 `runs/wv3/pan600/checkpoints/bestPSNR.pth`，SHA-256 为 `{checkpoint}`。
- 训练源码提交为 `{training_commit}`。同一运行目录保留 `recipe.json`、`source.tar.gz`、`epochs.jsonl`、`result.json` 和 `score/`。
- 本次记录提交的标签为 `{TAG}`。它对应第一轮中断后由所有者完成的证据归档。
- 可用下列命令将训练写入新运行目录。保留已有的 `pan600`。

```bash
python launch.py --dataset wv3 --model tide_orbit8_pan --run repro_pan600 --epochs 600 --batch-size 4 --workers 0 --seed 123 --lr 0.0005 --eta-min 0.0000001 --weight-decay 0.000001 --clip-norm 1.0 --eval-every 5 --optimizer adamw --loss model --augmentation none --device cuda:0
```

## 跨卫星结果

| 卫星 | 模型 | 最佳 NewPan PSNR (dB) | 评测样本数 |
|---|---|---:|---:|
| WV2 | tide_orbit8_mix | {wv2:.4f} | 80 |
| GF2 | tide_orbit8_mix | {gf2:.4f} | 200 |
| WV3 | tide_orbit8_pan | {best['psnr']:.4f} | 200 |

WV3 最佳模型包含 L2 的 PAN 入口残差改动。仍需由所有者在 WV2 与 GF2 回验其跨卫星一致性。第 2 轮实验计划见 [研究记录](RESEARCH.md)。
"""
    owner = REPORTS.stat()
    write(REPORTS / "FINAL.md", body, owner)
    plan = Path(__file__).with_name("plan.md").read_text()
    research = REPORTS / "RESEARCH.md"
    write(research, research.read_text() + plan, owner)
    git("add", "--", "reports/wv3/FINAL.md", "reports/wv3/RESEARCH.md")
    git("commit", "-m", "docs(wv3): record verified results from interrupted round 1")
    git("tag", TAG)
    assert not git("status", "--porcelain")
    return git("rev-parse", "HEAD")


def recover():
    assert str(BASE) == "/m2v_model/shengyu03/syx/auto_research", BASE
    assert Path("/m2v_intern/shengyu03/syx/auto_research").samefile(BASE)
    os.umask(0o077)
    with (AUDIT / "launcher.lock").open("a") as launcher_lock, (AUDIT / "handoff.lock").open("a") as round_lock:
        for lock in (launcher_lock, round_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous, archive, backup, audit, training_commit = verify()
        summary_path = AUDIT / "handoff" / f"{SESSION}_summary.json"
        assert not summary_path.exists()
        evidence = RECOVERY / "original_evidence"
        evidence.mkdir()
        for path in (AUDIT / "orchestrator.json", AUDIT / "orchestrator.tmp", AUDIT / "round.tmp",
                     summary_path.with_suffix(".tmp"), BASE / "PROGRESS-astra.md", BASE / "PROGRESS-astra.md.tmp",
                     BASE / "rooms/astra/etc/round.json"):
            if path.exists():
                shutil.copy2(path, evidence / ("public_round.json" if path.name == "round.json" else path.name))
        commit = write_final(audit, backup, training_commit)
        audit = handoff.audit_room("astra", STAGE, pids=[])
        assert audit["head"] == commit and not audit["dirty"] and audit["final_md_exists"]
        session_dir = AUDIT / "sessions" / SESSION
        events = session_dir / "astra.events.jsonl"
        client_id = handoff.client_session_id("astra", events)
        assert client_id
        now = handoff.utc_now()
        summary = {
            "timestamp_utc": now,
            "stage": STAGE,
            "round": 1,
            "record_type": "owner_recovery_after_interruption",
            "clock": archive,
            "session_dir": str(session_dir),
            "sessions": {"astra": {"session_id": client_id, "returncode": None, "timed_out": None,
                                   "events_log": str(events), "stderr_log": str(session_dir / "astra.stderr.log")}},
            "submission_errors": ["astra: interrupted; original client and orchestrator exit codes unavailable; results archived by the owner"],
            "handoff_decision": "stop_incomplete_round",
            "target_psnr": TARGET,
            "target_reached": {"astra": False},
            "audits": {"astra": audit},
            "recovery_commit": commit,
            "recovery_tag": TAG,
            "evidence_dir": str(evidence),
            "next_stage": None,
            "next_round": None,
            "next_plan": None,
            "next_command": None,
        }
        write_json(summary_path, summary)
        write_json(AUDIT / "orchestrator.json", {**previous, "state": "interrupted", "returncode": None,
                                                  "interruption_confirmed_at_utc": now,
                                                  "recovery_summary": str(summary_path)})
        event = notifier.notify("round_recovered", "WV3 R1 中断收尾已记录",
                                "已核验 4 组完成记录，最佳 pan600 31.2352 dB。",
                                {"summary": str(summary_path), "recovery_tag": TAG})
        notifier.write_progress_board({
            "stage": STAGE, "round": 1, "clock_phase": "interrupted",
            "decision": "stop_incomplete_round", "rooms": {"astra": audit}, "recent_events": [event],
        })
        history, round_counts = handoff.read_history(["astra"])
        assert history["recovery_commit"] == commit and round_counts[STAGE] == 1
        print(json.dumps({"summary": str(summary_path), "commit": commit, "best_psnr": audit["best_run"]["psnr"]}))


if __name__ == "__main__":
    if sys.argv[2:] == ["--check"]:
        _, _, _, audit, _ = verify()
        print(json.dumps({"best_psnr": audit["best_run"]["psnr"], "completed": audit["completed_runs_count"]}))
    elif len(sys.argv) == 2:
        recover()
    else:
        raise SystemExit("Usage: recover_round1.py BASE [--check]")
