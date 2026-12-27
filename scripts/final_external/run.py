"""Freeze forecasts for every skill cohort, then generate the policy references."""

import argparse
import hashlib
import json
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.final_run import common
from scripts.revision import direct, fit, simulation

from .score import MODEL, cohort_rows, tables
from .world import LIMIT, WORLDS, K, observed, reference

BASELINES = ("crn", "timegan")
SEEDS = (42, 43, 44)


def plan(smoke, device):
    cfg = json.loads(Path("configs/revision.json").read_text())
    if cfg["model_seeds"] != list(SEEDS) or cfg["budget_window"] != K:
        raise ValueError("Unexpected baseline configuration")
    if (cfg["train"], cfg["validation"], cfg["test"], cfg["steps"]) != (14000, 2000, 4000, 30):
        raise ValueError("Unexpected cohort size")
    if cfg["draws"] != 20 or cfg["student_bootstrap"] != 1000 or cfg["action_budget"] != LIMIT:
        raise ValueError("Unexpected budget or sampling plan")
    if smoke:
        cfg.update(smoke=True, train=288, validation=48, test=64, draws=4, student_bootstrap=25)
    cohorts = {"easy_first": [1900001]} if smoke else {k: list(v) for k, v in WORLDS.items()}
    files = common.signature()
    for name in (
        "scripts/final_external/run.py",
        "scripts/final_external/score.py",
        "scripts/final_external/world.py",
        "scripts/final_external/protocol.md",
        "scripts/revision/fit.py",
        "scripts/revision/direct.py",
        "scripts/revision/simulation.py",
        "src/config.py",
        "src/baselines/__init__.py",
        "src/baselines/timegan.py",
        "src/model/baselines.py",
        "src/training.py",
    ):
        files[name] = fit.digest(Path(name))
    return dict(
        smoke=smoke,
        device=device,
        cohorts=cohorts,
        cfg=cfg,
        files=files,
        methods=[MODEL, *BASELINES, "g_computation"],
        oracle_draws=4 if smoke else 64,
        primary="budget_regret",
        secondary="budget_value_mae",
        rates=list(common.RATES),
        baseline_rates=cfg["lr_candidates"],
        torch=str(torch.__version__),
        numpy=np.__version__,
    )


def status(root, phase, **fields):
    info = dict(time=datetime.now().astimezone().isoformat(), phase=phase, **fields)
    fit.write(root / "status.json", info)
    print(json.dumps(info), flush=True)


def regression(data):
    # The prediction at the initial step uses only profile and first item.
    train, test = data["train_idx"], data["test_idx"]
    idx = np.concatenate([train, test])
    x = data["X"][idx].astype(float)
    a, t, y = [data[k][idx, :K] for k in ("A", "T", "Y")]
    past, policy = direct.history(t, y)
    with threadpool_limits(limits=1):
        pred = direct.recursion(x, a, t, y.astype(float), past, policy, len(train))
    return pred[:, 0] / K


def train_baseline(data, spec, method, folder, progress):
    device, cfg = spec["device"], spec["cfg"]
    progress("select", method=method)
    selected = folder / "validation" / "selection.json"
    if not selected.exists():
        fit.select(data, cfg, method, None, selected.parent, device)
    selection = common.read(selected)
    if not all(np.isfinite(v["brier"]) for v in selection["candidates"]):
        raise ValueError("Nonfinite validation loss")
    winner = min(selection["candidates"], key=lambda r: r["brier"])
    if winner != selection["winner"]:
        raise ValueError("Invalid validation winner")
    result = {}
    for seed in SEEDS:
        progress("fit_predict", method=method, seed=seed)
        dest = folder / str(seed)
        dest.mkdir(exist_ok=True)
        if seed == SEEDS[0]:
            checkpoint = selected.parent / winner["checkpoint"]
        else:
            checkpoint = fit.fit(data, cfg, method, "full", winner["lr"], seed, None, dest, device)
        digest = fit.digest(checkpoint)
        if digest != common.read(checkpoint.parent / "trained.json")["sha256"]:
            raise ValueError("Checkpoint integrity check failed")
        estimates = dest / "estimates.npz"
        done = dest / "complete.json"
        if not done.exists():
            model = fit.load(checkpoint, device)
            paths = [
                simulation.simulate(
                    model, data, data["test_idx"], device, cfg["draws"], 23017, policy=p
                )
                for p in range(4)
            ]
            del model
            np.savez(
                estimates,
                budget=np.stack([v for v, _ in paths], axis=1),
                cost=np.stack([c for _, c in paths], axis=1),
            )
        common.lock(
            done,
            dict(
                checkpoint=digest,
                estimates_sha256=fit.digest(estimates),
                test_idx_sha256=hashlib.sha256(
                    data["test_idx"].astype("<i8").tobytes()
                ).hexdigest(),
                selection=fit.digest(selected),
            ),
        )
        with np.load(estimates, allow_pickle=False) as f:
            result[seed] = dict(f)
    return result


def validate(values, costs, n):
    if (
        values.shape != (n, 4)
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
    ):
        raise ValueError("Invalid group value estimates")
    if costs is not None:
        if (
            costs.shape != (n, 4)
            or not np.isfinite(costs).all()
            or costs.min() < 0
            or costs.max() > LIMIT
        ):
            raise ValueError("Invalid budget use")
        np.testing.assert_array_equal(costs[:, :2], LIMIT)


def forecasts(folder, data, spec, progress):
    n = spec["cfg"]["test"]
    common.lock(folder / "inputs.json", common.check_data(data))
    progress("fit_predict", method="g_computation")
    v = regression(data)
    validate(v, None, n)
    result = {("g_computation", "fixed"): (v, None)}
    for method in (MODEL, *BASELINES):
        if method == MODEL:
            progress("fit_predict", method=MODEL)
            fitted = common.fit_predict(data, folder / method, spec["device"], smoke=spec["smoke"])
        else:
            fitted = train_baseline(data, spec, method, folder / method, progress)
        for seed in SEEDS:
            value, cost = fitted[seed]["budget"], fitted[seed]["cost"]
            if value.shape != (n, 4, K) or value.min() < 0 or value.max() > 1:
                raise ValueError("Invalid budget trajectories")
            mean = value.mean(axis=2, dtype=float)
            validate(mean, cost, n)
            result[(method, seed)] = (mean, cost)
        del fitted
        if spec["device"] == "cuda":
            torch.cuda.empty_cache()
    return result


def save_forecasts(folder, predictions):
    arrays = {}
    for (method, seed), (value, cost) in predictions.items():
        arrays[f"{method}_{seed}"] = value
        if cost is not None:
            arrays[f"{method}_{seed}_cost"] = cost
    np.savez(folder / "forecasts.npz", **arrays)
    checks = {
        f.relative_to(folder).as_posix(): fit.digest(f)
        for f in folder.rglob("*")
        if f.suffix in (".json", ".npz", ".pt")
    }
    common.lock(folder / "frozen.json", checks)


def load_forecasts(folder, n):
    for name, digest in common.read(folder / "frozen.json").items():
        if fit.digest(folder / name) != digest:
            raise ValueError(f"Changed forecast input at {folder / name}")
    arrays = {}
    with np.load(folder / "forecasts.npz") as f:
        for method in (MODEL, *BASELINES, "g_computation"):
            for seed in ("fixed",) if method == "g_computation" else SEEDS:
                values, costs = f[f"{method}_{seed}"], f.get(f"{method}_{seed}_cost")
                validate(values, costs, n)
                arrays[method, seed] = (values, costs)
    return arrays


def run(root, spec):
    t0 = time.perf_counter()
    common.lock(root / "protocol.json", spec)
    cfg = spec["cfg"]
    groups = [(c, seed) for c, seeds in spec["cohorts"].items() for seed in seeds]
    records = {}
    for i, (curriculum, seed) in enumerate(groups):
        world = f"{curriculum}_{seed}"
        folder = root / world

        def progress(phase, **kwargs):
            status(root, phase, world=world, cohort=i + 1, total=len(groups), **kwargs)

        if not (folder / "frozen.json").exists():
            progress("generating")
            data = observed(cfg, curriculum, seed)
            pred = forecasts(folder, data, spec, progress)
            save_forecasts(folder, pred)
            del data, pred
        records[world] = load_forecasts(folder, cfg["test"])
        progress("frozen")
    logged = {"protocol.json": fit.digest(root / "protocol.json")}
    logged.update({f"{w}/frozen.json": fit.digest(root / w / "frozen.json") for w in records})
    common.lock(root / "sealed.json", logged)
    cohorts = {}
    for i, (curriculum, seed) in enumerate(groups):
        key = f"{curriculum}_{seed}"
        status(root, "reference_and_ci", world=key, cohort=i + 1, total=len(groups))
        truth, cost = reference(cfg, curriculum, seed, spec["oracle_draws"])
        validate(truth, cost, cfg["test"])
        np.savez(root / key / "reference.npz", value=truth, cost=cost)
        logged[f"{key}/reference.npz"] = fit.digest(root / key / "reference.npz")
        cohorts[key] = cohort_rows(
            key, curriculum, truth, cost, records[key], cfg["student_bootstrap"], seed
        )
    results = tables(cohorts)
    if len(results["seeds"]) != 10 * len(groups):
        raise ValueError("Missing fits")
    for label, frame in results.items():
        tmp = root / f"{label}.tmp"
        dest = tmp.with_suffix(".csv")
        frame.to_csv(tmp, index=False)
        os.replace(tmp, dest)
        logged[dest.name] = fit.digest(dest)
    logged["sealed.json"] = fit.digest(root / "sealed.json")
    if spec != plan(spec["smoke"], spec["device"]):
        raise ValueError("Code or plan changed during fitting")
    fit.write(root / "complete.json", dict(checksums=logged, seconds=time.perf_counter() - t0))
    status(root, "done", cohorts=len(groups), seconds=time.perf_counter() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec = plan(args.smoke, args.device)
    root = common.BASE / "external"
    if args.smoke:
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
        root = common.BASE / "external_smoke" / key
    try:
        with threadpool_limits(limits=2):
            run(root, spec)
    except Exception:
        status(root, "failed", detail=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
