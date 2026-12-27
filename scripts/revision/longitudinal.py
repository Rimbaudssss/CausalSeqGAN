"""E7 fixed-assignment effect curves and E8 conditional response forecasts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .longitudinal_data import CONFIG, days, posttests
from .longitudinal_models import NETWORKS, crossfit, hyperparameters
from .longitudinal_scores import cluster_weights, describe, save, score_days, score_trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.smoke or args.prepare_only else args.device)
    draws = 40 if args.smoke else CONFIG["student_bootstrap"]
    settings = dict(
        smoke=args.smoke,
        prepare_only=args.prepare_only,
        device=str(device),
        predictions_per_arm=2 if args.smoke else CONFIG["draws"],
        batch=CONFIG["batch"],
        student_bootstrap=draws,
        split_seed=CONFIG["split_seed"],
        seeds=CONFIG["model_seeds"][:1] if args.smoke else CONFIG["model_seeds"],
        models={m: hyperparameters(m, args.smoke) for m in NETWORKS},
    )
    filename = out / "longitudinal_run.json"
    if (
        filename.exists()
        and json.loads(filename.read_text(encoding="utf8"))["settings"] != settings
    ):
        raise ValueError("Choose a fresh output directory for a different protocol.")
    start = time.monotonic()

    def status(state):
        tmp = filename.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(settings=settings, status=state, seconds=time.monotonic() - start), indent=2
            ),
            encoding="utf8",
        )
        tmp.replace(filename)

    status("preparing")
    torch.set_num_threads(2)
    runtimes = []
    with threadpool_limits(limits=2):
        datasets = {"e7": posttests(out), "e8": days(out)}
        save(
            out,
            "longitudinal_inputs",
            [p.signature() for group in datasets.values() for p in group],
        )
        for endpoint, panels in datasets.items():
            sizes = np.cumsum([len(p.y) for p in panels])
            weights = np.split(
                cluster_weights(np.concatenate([p.subject for p in panels]), draws),
                sizes[:-1],
                axis=1,
            )
            describe(panels, endpoint, out, weights)
            print(
                f"[{endpoint}] {len(panels)} panels, {sizes[-1]} assignments or opened days",
                flush=True,
            )
            if args.prepare_only:
                continue
            status(endpoint)
            pred = crossfit(panels, device, args.smoke, runtimes, endpoint)
            save(out, "longitudinal_runtime", runtimes)
            if endpoint == "e7":
                score_trials(panels, pred, weights, out)
            else:
                score_days(panels[0], pred[panels[0].name], weights[0], out)
    status("prepared" if args.prepare_only else "complete")


if __name__ == "__main__":
    main()
