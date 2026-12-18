#!/usr/bin/env python3
"""Reuse the Pan launcher and close the audit after the approved WV3 round."""
import os
from pathlib import Path
import sys

ROUND_ARGS = [
    "run", "--agents", "astra", "--stage", "stage3_wv3", "--start-round", "2",
    "--require-unstarted-round", "--hours", "24", "--grace-hours", "4",
    "--single-stage", "--router-mode", "rule", "--astra-model", "gpt-6.3-astra",
    "--astra-effort", "high",
]


def close_without_scheduling(route, args, plan, reached, errors, **kwargs):
    decision, next_plan, metadata = route(args, plan, reached, errors, **kwargs)
    if next_plan is not None:
        return "stop_after_requested_round", None, {
            "mode": "operator_one_round",
            "suppressed_decision": decision,
            "suppressed_plan": next_plan.to_dict(),
        }
    return decision, None, metadata


def main():
    base = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(base / "operator"))
    os.environ["PAN_ROOM_SCOPE"] = "astra"
    os.environ["PAN_LOCAL_ONLY"] = "1"

    if sys.argv[1:] == ["--launch"] or sys.argv[1:2] == ["_supervise"]:
        import launch_auto

        wrapper = str(Path(__file__).resolve())
        launch_auto.__file__ = wrapper
        launch_auto.HANDOFF = wrapper
        if sys.argv[1:] == ["--launch"]:
            sys.argv[1:] = ROUND_ARGS
        return launch_auto.main()

    if sys.argv[1:] != ROUND_ARGS:
        raise SystemExit("Run this script with --launch")

    import handoff

    route = handoff.route_after_round
    handoff.route_after_round = lambda args, plan, reached, errors, **kwargs: close_without_scheduling(
        route, args, plan, reached, errors, **kwargs
    )
    return handoff.main()


if __name__ == "__main__":
    raise SystemExit(main())
