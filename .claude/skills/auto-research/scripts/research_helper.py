#!/usr/bin/env python3
"""Zero-dependency CLI helper for autonomous research budget math and curve triage.

Subcommands:
  budget          Compute exact ETA, deadline margins, and feasible runs/epochs.
  diagnose-curve  Analyze a training log (JSONL or CSV) for overfitting, high-LR
                  peak noise, plateau length, and cumulative decoupled weight decay.
  compare         Align baseline vs candidate logs at matched epochs to support
                  disciplined early-stopping decisions.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
import sys
from typing import Any


def parse_utc(value: str) -> dt.datetime:
    text = value.strip()
    if text.isdigit():
        return dt.datetime.fromtimestamp(int(text), tz=dt.timezone.utc)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Error: log file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Error: log file is empty: {path}")
    if path.suffix.lower() == ".csv":
        rows = []
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append({k: _maybe_float(v) for k, v in row.items()})
        return rows
    # Default: JSONL (skip blank or non-JSON lines defensively)
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    if not rows:
        raise SystemExit(f"Error: no valid records parsed from {path}")
    return rows


def _maybe_float(v: Any) -> Any:
    if isinstance(v, (int, float)):
        return v
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        num = float(s)
        return int(num) if num.is_integer() and "." not in s and "e" not in s.lower() else num
    except ValueError:
        return s


def _to_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _pick_key(rows: list[dict[str, Any]], preferred: str | None, candidates: list[str]) -> str | None:
    if preferred:
        if any(preferred in r and _to_float(r.get(preferred)) is not None for r in rows):
            return preferred
    for cand in candidates:
        if any(cand in r and _to_float(r.get(cand)) is not None for r in rows):
            return cand
    return None


def cmd_budget(args: argparse.Namespace) -> int:
    now = parse_utc(args.now_utc) if args.now_utc else dt.datetime.now(dt.timezone.utc)
    if args.deadline_utc:
        deadline = parse_utc(args.deadline_utc)
        remaining_sec = (deadline - now).total_seconds()
    elif args.remaining_hours is not None:
        remaining_sec = args.remaining_hours * 3600.0
        deadline = now + dt.timedelta(seconds=remaining_sec)
    else:
        raise SystemExit("Error: pass either --deadline-utc or --remaining-hours")

    grace_sec = args.grace_minutes * 60.0
    hard_deadline = deadline + dt.timedelta(seconds=grace_sec)

    train_sec = args.epochs * args.sec_per_epoch
    overhead_sec = (args.warmup_minutes + args.eval_minutes) * 60.0
    total_sec = train_sec + overhead_sec

    eta = now + dt.timedelta(seconds=total_sec)
    margin_proposal_min = (deadline - eta).total_seconds() / 60.0
    margin_hard_min = (hard_deadline - eta).total_seconds() / 60.0

    feasible_before_proposal = remaining_sec >= total_sec
    feasible_before_hard = (remaining_sec + grace_sec) >= total_sec
    max_runs_before_proposal = max(0, int(remaining_sec // total_sec)) if total_sec > 0 else 0
    max_epochs_before_proposal = max(0, int((remaining_sec - overhead_sec) // args.sec_per_epoch)) if args.sec_per_epoch > 0 else 0

    report = {
        "now_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "proposal_deadline_utc": deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hard_deadline_utc": hard_deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "remaining_before_proposal_hours": round(remaining_sec / 3600.0, 3),
        "estimated_run_hours": round(total_sec / 3600.0, 3),
        "estimated_completion_utc": eta.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "margin_before_proposal_minutes": round(margin_proposal_min, 1),
        "margin_before_hard_minutes": round(margin_hard_min, 1),
        "fits_before_proposal_deadline": feasible_before_proposal,
        "fits_before_hard_deadline": feasible_before_hard,
        "max_full_runs_before_proposal": max_runs_before_proposal,
        "max_epochs_fitting_before_proposal": max_epochs_before_proposal,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_diagnose_curve(args: argparse.Namespace) -> int:
    rows = load_rows(Path(args.log))
    ep_key = _pick_key(rows, args.epoch_key, ["epoch", "step", "iter"])
    metric_key = _pick_key(rows, args.metric, ["val_metric", "val_score", "val_acc", "val_f1", "val_loss"])
    if not metric_key:
        # Auto-detect first numeric key starting with 'val_'
        for r in rows:
            for k, v in r.items():
                if k.startswith("val_") and _to_float(v) is not None:
                    metric_key = k
                    break
            if metric_key:
                break
    loss_key = _pick_key(rows, args.loss_key, ["train_loss", "loss", "tr_loss"])
    lr_key = _pick_key(rows, args.lr_key, ["lr", "learning_rate"])

    if not metric_key:
        raise SystemExit(f"Error: metric key '{args.metric}' not found in {args.log}")

    eval_pts: list[tuple[float, float, float | None, float | None]] = []
    all_lrs: list[float] = []
    last_epoch = 0.0
    for idx, r in enumerate(rows, 1):
        ep = _to_float(r.get(ep_key)) if ep_key else float(idx)
        if ep is None:
            ep = float(idx)
        last_epoch = max(last_epoch, ep)
        lr = _to_float(r.get(lr_key)) if lr_key else None
        if lr is not None:
            all_lrs.append(lr)
        val = _to_float(r.get(metric_key))
        loss = _to_float(r.get(loss_key)) if loss_key else None
        if val is not None:
            eval_pts.append((ep, val, loss, lr))

    if not eval_pts:
        raise SystemExit(f"Error: no numeric entries for '{metric_key}' in {args.log}")

    better = (lambda a, b: a < b) if args.lower_is_better else (lambda a, b: a > b)
    best_pt = eval_pts[0]
    for pt in eval_pts[1:]:
        if better(pt[1], best_pt[1]):
            best_pt = pt
    first_pt = eval_pts[0]
    final_pt = eval_pts[-1]

    best_ep, best_val, best_loss, best_lr = best_pt
    final_ep, final_val, final_loss, final_lr = final_pt
    peak_to_final = (best_val - final_val) if args.lower_is_better else (final_val - best_val)
    # Negative peak_to_final means degradation after peak regardless of metric direction
    degradation = -peak_to_final

    epochs_since_best = final_ep - best_ep
    frac_since_best = epochs_since_best / max(final_ep, 1.0)

    train_loss_drop_after_best = None
    if best_loss is not None and final_loss is not None and best_loss != 0:
        train_loss_drop_after_best = (best_loss - final_loss) / abs(best_loss)

    init_lr = all_lrs[0] if all_lrs else first_pt[3]
    lr_ratio_at_best = (best_lr / init_lr) if (best_lr is not None and init_lr and init_lr > 0) else None

    cum_wd_frac = None
    if args.wd is not None and args.steps_per_epoch is not None and all_lrs:
        decay_sum = args.wd * args.steps_per_epoch * sum(all_lrs)
        cum_wd_frac = 1.0 - math.exp(-decay_sum)

    flags: list[str] = []
    actions: list[str] = []

    if frac_since_best <= 0.10:
        flags.append("STILL_CLIMBING_OR_TERMINAL_PEAK")
        actions.append("Model peaked near the end; no late-stage overfitting detected. Consider longer training or confirm convergence.")
    if frac_since_best >= 0.25 and degradation > 0:
        if train_loss_drop_after_best is not None and train_loss_drop_after_best > 0.015:
            flags.append("OVERFITTING_AFTER_BEST")
            actions.append(
                f"Train loss kept dropping ({train_loss_drop_after_best*100:.1f}%) after epoch {best_ep:g} while val degraded by {degradation:.4f}. "
                "Inspect train-vs-val gap, parameter L2 norms, regularization strength, or data diversity."
            )
        else:
            flags.append("LATE_PLATEAU_OR_DRIFT")
            actions.append("Validation plateaued after best epoch; check whether optimization noise or underfitting limits further progress.")
    if lr_ratio_at_best is not None and lr_ratio_at_best >= 0.30 and frac_since_best >= 0.20:
        flags.append("HIGH_LR_PEAK_NOISE")
        actions.append(
            f"Best epoch occurred at high LR ({best_lr:.2e}, {lr_ratio_at_best*100:.0f}% of init LR). "
            "Candidate for short low-LR cosine resume from best checkpoint to settle SGD noise."
        )
    if cum_wd_frac is not None and cum_wd_frac < 0.005:
        flags.append("NEGLIGIBLE_WEIGHT_DECAY")
        actions.append(
            f"Cumulative decoupled weight decay is ~{cum_wd_frac*100:.4f}% (effectively zero regularization). "
            "If overfitting under low/no augmentation, test stronger decoupled weight decay."
        )
    if not flags:
        flags.append("HEALTHY_CONVERGENCE")
        actions.append("Curve appears healthy; run white-box train-split error slicing to find next structural bottleneck.")

    summary = {
        "log": str(args.log),
        "metric": metric_key,
        "direction": "lower_is_better" if args.lower_is_better else "higher_is_better",
        "total_epochs_logged": last_epoch,
        "eval_points": len(eval_pts),
        "best_epoch": best_ep,
        "best_val": round(best_val, 6),
        "final_eval_epoch": final_ep,
        "final_val": round(final_val, 6),
        "degradation_after_best": round(degradation, 6) + 0.0,
        "epochs_since_best": epochs_since_best,
        "fraction_since_best": round(frac_since_best, 3),
        "train_loss_at_best": round(best_loss, 6) if best_loss is not None else None,
        "train_loss_at_final": round(final_loss, 6) if final_loss is not None else None,
        "train_loss_drop_after_best_pct": round(train_loss_drop_after_best * 100.0, 2) if train_loss_drop_after_best is not None else None,
        "lr_at_best": best_lr,
        "lr_ratio_at_best": round(lr_ratio_at_best, 3) if lr_ratio_at_best is not None else None,
        "approx_cumulative_wd_pct": round(cum_wd_frac * 100.0, 4) if cum_wd_frac is not None else None,
        "regime_flags": flags,
        "recommended_checks": actions,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    base_rows = load_rows(Path(args.base))
    cand_rows = load_rows(Path(args.cand))

    ep_key_b = _pick_key(base_rows, args.epoch_key, ["epoch", "step", "iter"])
    ep_key_c = _pick_key(cand_rows, args.epoch_key, ["epoch", "step", "iter"])
    m_b = _pick_key(base_rows, args.metric, ["val_metric", "val_score", "val_acc", "val_f1", "val_loss"])
    m_c = _pick_key(cand_rows, args.metric, ["val_metric", "val_score", "val_acc", "val_f1", "val_loss"])
    if not m_b:
        for r in base_rows:
            for k, v in r.items():
                if k.startswith("val_") and _to_float(v) is not None:
                    m_b = k
                    break
            if m_b:
                break
    if not m_c:
        for r in cand_rows:
            for k, v in r.items():
                if k.startswith("val_") and _to_float(v) is not None:
                    m_c = k
                    break
            if m_c:
                break
    l_b = _pick_key(base_rows, args.loss_key, ["train_loss", "loss", "tr_loss"])
    l_c = _pick_key(cand_rows, args.loss_key, ["train_loss", "loss", "tr_loss"])

    if not m_b or not m_c:
        raise SystemExit(f"Error: metric '{args.metric}' missing in base or candidate log")

    def index_by_epoch(rows: list[dict[str, Any]], ep_k: str | None, m_k: str, l_k: str | None) -> dict[float, tuple[float, float | None]]:
        out: dict[float, tuple[float, float | None]] = {}
        for i, r in enumerate(rows, 1):
            ep = _to_float(r.get(ep_k)) if ep_k else float(i)
            val = _to_float(r.get(m_k))
            loss = _to_float(r.get(l_k)) if l_k else None
            if ep is not None and val is not None:
                out[ep] = (val, loss)
        return out

    b_map = index_by_epoch(base_rows, ep_key_b, m_b, l_b)
    c_map = index_by_epoch(cand_rows, ep_key_c, m_c, l_c)
    shared_epochs = sorted(set(b_map).intersection(c_map))
    if not shared_epochs:
        raise SystemExit("Error: no overlapping evaluated epochs between base and candidate")

    sign = -1.0 if args.lower_is_better else 1.0
    better = (lambda a, b: a < b) if args.lower_is_better else (lambda a, b: a > b)

    cand_best_ep, cand_best_val = max(c_map.items(), key=lambda kv: sign * kv[1][0])[0], None
    cand_best_val = c_map[cand_best_ep][0]
    cand_last_ep = max(c_map)
    cand_last_val = c_map[cand_last_ep][0]
    base_best_up_to_now_ep = max(
        (ep for ep in b_map if ep <= cand_last_ep),
        key=lambda ep: sign * b_map[ep][0],
    )
    base_best_up_to_now_val = b_map[base_best_up_to_now_ep][0]

    print(f"{'Epoch':>7} | {'Base':>10} | {'Cand':>10} | {'Gain(C-B)':>10} | {'BaseLoss':>9} | {'CandLoss':>9}")
    print("-" * 70)
    # Show up to 16 evenly spaced matched epochs including first and last
    if len(shared_epochs) > 16:
        idxs = sorted({round(i * (len(shared_epochs) - 1) / 15) for i in range(16)})
        shown = [shared_epochs[i] for i in idxs]
    else:
        shown = shared_epochs

    gains: list[float] = []
    for ep in shared_epochs:
        gains.append(sign * (c_map[ep][0] - b_map[ep][0]))

    for ep in shown:
        bv, bl = b_map[ep]
        cv, cl = c_map[ep]
        gain = sign * (cv - bv)
        bl_s = f"{bl:.5f}" if bl is not None else "   n/a   "
        cl_s = f"{cl:.5f}" if cl is not None else "   n/a   "
        print(f"{ep:7g} | {bv:10.5f} | {cv:10.5f} | {gain:+10.5f} | {bl_s:>9} | {cl_s:>9}")

    latest_gain = gains[-1]
    best_gain_so_far = sign * (cand_best_val - base_best_up_to_now_val)
    epochs_since_cand_best = cand_last_ep - cand_best_ep
    degrading = sign * (cand_last_val - cand_best_val) < 0

    verdict = "CONTINUE"
    reason = "Candidate remains competitive or is still improving."
    if epochs_since_cand_best >= args.early_stop_patience and degrading and latest_gain <= -abs(args.lag_threshold):
        verdict = "CONSIDER_EARLY_STOP"
        reason = (
            f"Candidate peaked {epochs_since_cand_best:g} epochs ago (ep {cand_best_ep:g}), "
            f"is degrading, and lags baseline by {latest_gain:+.5f} at ep {shared_epochs[-1]:g}. "
            "Verify whether strong aug/reg explains lag; otherwise stop and formally evaluate best ckpt."
        )
    elif best_gain_so_far > 0 and not degrading:
        verdict = "STRONG_KEEP"
        reason = f"Candidate leads matched-epoch best by {best_gain_so_far:+.5f} without degradation."

    print("\n" + json.dumps({
        "matched_epochs": len(shared_epochs),
        "latest_matched_epoch": shared_epochs[-1],
        "latest_gain": round(latest_gain, 6),
        "cand_best_epoch": cand_best_ep,
        "cand_best_val": round(cand_best_val, 6),
        "base_best_up_to_cand_epoch": base_best_up_to_now_ep,
        "base_best_up_to_cand_val": round(base_best_up_to_now_val, 6),
        "matched_best_gain": round(best_gain_so_far, 6),
        "epochs_since_cand_best": epochs_since_cand_best,
        "verdict": verdict,
        "reason": reason,
    }, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Autonomous research budget & curve analysis helper.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("budget", help="Compute exact ETA, deadline margins, and feasible runs.")
    pb.add_argument("--deadline-utc", help="Proposal deadline (ISO-8601 UTC or unix seconds).")
    pb.add_argument("--remaining-hours", type=float, help="Alternative to --deadline-utc.")
    pb.add_argument("--now-utc", help="Optional current UTC override for testing.")
    pb.add_argument("--sec-per-epoch", type=float, required=True, help="Measured steady-state sec/epoch.")
    pb.add_argument("--epochs", type=int, required=True, help="Planned epochs.")
    pb.add_argument("--warmup-minutes", type=float, default=5.0, help="Cold start / cache warmup overhead (min).")
    pb.add_argument("--eval-minutes", type=float, default=5.0, help="Final formal evaluation overhead (min).")
    pb.add_argument("--grace-minutes", type=float, default=0.0, help="Hard-cutoff grace window after proposal deadline (min).")
    pb.set_defaults(func=cmd_budget)

    pd = sub.add_parser("diagnose-curve", help="Diagnose training curve regime from JSONL/CSV log.")
    pd.add_argument("--log", required=True, help="Path to epochs.jsonl or CSV training log.")
    pd.add_argument("--metric", default=None, help="Validation metric column/key (auto-detects first numeric val_* key if omitted).")
    pd.add_argument("--epoch-key", default=None, help="Epoch/step column/key.")
    pd.add_argument("--loss-key", default=None, help="Train loss column/key.")
    pd.add_argument("--lr-key", default=None, help="Learning rate column/key.")
    pd.add_argument("--lower-is-better", action="store_true", help="Set if lower metric is better (e.g., loss/error).")
    pd.add_argument("--wd", type=float, default=None, help="Optional AdamW weight_decay for cumulative decay estimate.")
    pd.add_argument("--steps-per-epoch", type=int, default=None, help="Optional optimizer steps per epoch.")
    pd.set_defaults(func=cmd_diagnose_curve)

    pc = sub.add_parser("compare", help="Matched-epoch comparison of baseline vs candidate logs.")
    pc.add_argument("--base", required=True, help="Baseline epochs.jsonl/CSV.")
    pc.add_argument("--cand", required=True, help="Candidate epochs.jsonl/CSV.")
    pc.add_argument("--metric", default=None, help="Validation metric column/key (auto-detects first numeric val_* key if omitted).")
    pc.add_argument("--epoch-key", default=None, help="Epoch/step column/key.")
    pc.add_argument("--loss-key", default=None, help="Train loss column/key.")
    pc.add_argument("--lower-is-better", action="store_true", help="Set if lower metric is better.")
    pc.add_argument("--early-stop-patience", type=float, default=40.0, help="Epochs without new best before flagging early stop.")
    pc.add_argument("--lag-threshold", type=float, default=0.15, help="Lag behind baseline at matched epoch to flag early stop.")
    pc.set_defaults(func=cmd_compare)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
