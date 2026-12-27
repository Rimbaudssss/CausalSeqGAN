"""Per-cell summaries, paired student intervals and cross-seed summaries."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .irt import BUDGET, FIXED


def policy_metrics(pred, truth):
    best = pred.argmax(axis=-1)
    value = np.take_along_axis(truth, best[..., None], axis=-1)[..., 0]
    return dict(
        value_mae=np.abs(pred - truth).mean(-1),
        regret=truth.max(-1) - value,
        selected=best,
        selected_value=value,
    )


def score(pred, oracle, cfg, out):
    effects = []
    curves = []
    for i, t in enumerate(cfg["t0"]):
        for action in range(1, pred["pulse"].shape[2]):

            def diff(batch):
                values = batch["pulse"][:, i, :, : cfg["steps"] - t].astype("d")
                return values[:, action] - values[:, 0]

            p, o = diff(pred), diff(oracle)
            bias = (p - o).mean(0)
            for j, e in enumerate(bias):
                curves.append(
                    dict(
                        t0=t,
                        action=action,
                        lag=j,
                        estimate=p[:, j].mean(),
                        truth=o[:, j].mean(),
                        bias=e,
                    )
                )
            for k in cfg["horizons"]:
                if k > o.shape[1]:
                    continue
                ref = o[:, :k].mean(1)
                err = p[:, :k].mean(1) - ref
                effects.append(
                    dict(
                        t0=t,
                        action=action,
                        K=k,
                        pehe=np.sqrt(np.mean(err**2)),
                        ate_error=abs(err.mean()),
                        bias=err.mean(),
                        terminal_bias=bias[k - 1],
                        cumulative_bias=bias[:k].sum(),
                        curve_rmse=np.sqrt(np.mean(bias[:k] ** 2)),
                        null_pehe=np.sqrt(np.mean(ref**2)),
                        null_ate_error=abs(ref.mean()),
                    )
                )
    pd.DataFrame(effects).to_csv(out / "effects.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "curves.csv", index=False)
    values = []
    for key, labels, ks in (("fixed", FIXED, cfg["horizons"]), ("budget", BUDGET, [20])):
        if key not in pred:
            continue
        for k in ks:
            est = pred.get(f"{key}_{k}", pred[key])[:, :, :k].mean((0, 2), dtype=float)
            ref = oracle[key][:, :, :k].mean((0, 2), dtype=float)
            estimates = policy_metrics(est, ref)
            for j, label in enumerate(labels):
                row = dict(
                    kind=key,
                    K=k,
                    policy=label,
                    pred=est[j],
                    truth=ref[j],
                    bias=est[j] - ref[j],
                    rank=int(1 + (est > est[j]).sum()),
                    chosen=labels[estimates["selected"]],
                    value_mae=estimates["value_mae"],
                    regret=estimates["regret"],
                )
                if key == "budget":
                    row.update(
                        pred_cost=pred["cost"][:, j].mean(), true_cost=oracle["cost"][:, j].mean()
                    )
                values.append(row)
            if key == "fixed" and k == 20:
                sub = policy_metrics(est[2:], ref[2:])
                values.append(
                    dict(
                        kind="timing",
                        K=k,
                        policy="early_minus_late",
                        pred=est[2] - est[3],
                        truth=ref[2] - ref[3],
                        bias=est[2] - est[3] - ref[2] + ref[3],
                        chosen=labels[2 + sub["selected"]],
                        regret=sub["regret"],
                        value_mae=sub["value_mae"],
                    )
                )
    pd.DataFrame(values).to_csv(out / "policies.csv", index=False)


def weights(n, draws, seed):
    rng = np.random.default_rng(seed)
    w = np.ones((draws + 1, n), dtype="f")
    for i in range(1, len(w)):
        w[i] = np.bincount(rng.integers(n, size=n), minlength=n)
    return w / n


def draw_scores(pred, truth, w):
    scores = {}
    for name in ("fixed", "budget"):
        if name not in pred:
            continue
        k = 20 if name == "budget" else 30
        p = w @ pred[name][:, :, :k].mean(-1, dtype="d")
        o = w @ truth[name][:, :, :k].mean(-1, dtype="d")

        def add(name, p, o):
            result = policy_metrics(p, o)
            for m in ("regret", "value_mae"):
                scores[name + "_" + m] = result[m]

        add(name, p, o)
        if name == "fixed":
            add(
                "timing",
                w @ pred.get("fixed_20", pred[name])[:, 2:, :20].mean(-1, dtype="d"),
                w @ truth[name][:, 2:, :20].mean(-1, dtype="d"),
            )
    if "pulse" in pred:
        delta = (pred["pulse"][:, 0].astype("d") - truth["pulse"][:, 0]).mean(-1)
        err = delta[:, 1:] - delta[:, :1]
        scores["pehe"] = np.sqrt(w @ (err**2)).mean(-1)
        scores["ate_error"] = np.abs(w @ err).mean(-1)
        for j in range(err.shape[1]):
            scores[f"bias_{j + 1}"] = w @ err[:, j]
    return scores


def comparisons(raw, out, cfg, replications):
    rows = []
    paired = []
    bias_coverage = []
    for metric in sorted({key for result in raw.values() for key in result}):
        by_method = {}
        for method in sorted({key[1] for key in raw}):
            seed_scores = []
            for rep in replications:
                replicates = [
                    v[metric]
                    for (d, m, s), v in raw.items()
                    if d == rep and m == method and metric in v
                ]
                if len(replicates) != (
                    1 if method in ("g_computation", "ipw", "dr") else len(cfg["model_seeds"])
                ):
                    break
                seed_scores.append(np.stack(replicates))
            if len(seed_scores) != len(replications):
                continue
            scores = np.stack(seed_scores)
            if metric.startswith("bias_"):
                for rep, dist in zip(replications, scores.mean(1)):
                    low, high = np.quantile(dist[1:], [0.025, 0.975])
                    bias_coverage.append(
                        dict(
                            method=method,
                            action=int(metric.split("_")[1]),
                            dataset=rep,
                            bias=dist[0],
                            lower=low,
                            upper=high,
                            covers_zero=bool(low <= 0 <= high),
                        )
                    )
            data_means = scores[:, :, 0].mean(1)
            draws = scores.mean((0, 1))
            by_method[method] = draws
            low, high = np.quantile(draws[1:], [0.025, 0.975])
            rows.append(
                dict(
                    method=method,
                    metric=metric,
                    mean=draws[0],
                    lower=low,
                    upper=high,
                    data_sd=data_means.std(ddof=1) if len(data_means) > 1 else None,
                    fit_sd_rms=np.sqrt(scores[:, :, 0].var(1, ddof=1).mean())
                    if scores.shape[1] > 1
                    else None,
                    n_data=len(replications),
                    n_training=scores.shape[1],
                )
            )
        if "scm_causal" not in by_method:
            continue
        for method, draws in by_method.items():
            if method == "scm_causal":
                continue
            delta = by_method["scm_causal"] - draws
            low, high = np.quantile(delta[1:], [0.025, 0.975])
            p = (1 + np.sum(np.abs(delta[1:] - delta[0]) >= abs(delta[0]))) / len(delta)
            paired.append(
                dict(
                    metric=metric,
                    against=method,
                    delta=delta[0],
                    lower=low,
                    upper=high,
                    p_bootstrap=p,
                    comparison="ablation" if method in cfg["ablations"] else "baseline",
                )
            )
    if bias_coverage:
        pd.DataFrame(bias_coverage).to_csv(out / "bias_coverage.csv", index=False)
    if not rows:
        raise RuntimeError("No complete replication set")
    summary = pd.DataFrame(rows)
    summary["eligible"] = ~summary.method.isin(cfg["ablations"]) & ~summary.metric.str.startswith(
        "bias"
    )
    summary["rank"] = (
        summary["mean"].where(summary.eligible).groupby(summary.metric).rank(method="min")
    )
    summary.to_csv(out / "primary.csv", index=False)
    table = pd.DataFrame(paired)
    if len(table):
        for _, group in table.groupby(["metric", "comparison"]):
            ordered = group.p_bootstrap.sort_values()
            table.loc[ordered.index, "p_holm"] = np.minimum(
                1, np.maximum.accumulate(ordered.to_numpy() * np.arange(len(group), 0, -1))
            )
    table.to_csv(out / "paired.csv", index=False)


def collect(root):
    timings = []
    for stamp in root.glob("datasets/*/models/*/*/complete.json"):
        dataset, _, method, seed = stamp.relative_to(root / "datasets").parts[:4]
        info = json.loads(stamp.read_text(encoding="utf8"))
        base = Path(info["checkpoint"]).parent
        training = json.loads((base / "trained.json").read_text(encoding="utf8"))
        timings.append(
            dict(
                dataset=dataset,
                method=method,
                seed=seed,
                **training,
                evaluation=info["eval_seconds"],
                rollout=info["rollout_seconds"],
            )
        )
    pd.DataFrame(timings).to_csv(root / "runtime.csv", index=False)
    for name in ("effects", "curves", "policies", "utility", "probes", "privacy"):
        frames = []
        filename = name + (".csv" if name in ("effects", "curves", "policies") else ".json")
        for path in root.glob("datasets/*/models/*/*/" + filename):
            if not (path.parent / "complete.json").exists():
                continue
            dataset, _, method, seed = path.relative_to(root / "datasets").parts[:4]
            frame = (
                pd.read_csv(path)
                if filename.endswith("csv")
                else pd.json_normalize(json.loads(path.read_text(encoding="utf-8")))
            )
            frames.append(frame.assign(dataset=dataset, method=method, training_seed=seed))
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            merged.to_csv(root / (name + ".csv"), index=False)
            if name in ("effects", "curves", "policies", "utility"):
                keys = {
                    "effects": ["t0", "action", "K"],
                    "curves": ["t0", "action", "lag"],
                    "policies": ["kind", "K", "policy"],
                    "utility": [],
                }
                grouped = merged.groupby(["dataset", "method", *keys[name]])
                numeric = [
                    c
                    for c in merged.select_dtypes(include="number")
                    if c not in keys[name] and c != "training_seed"
                ]
                table = grouped[numeric].agg(["mean", "std", "count"])
                table.columns = ["_".join(cols) for cols in table.columns]
                table.to_csv(root / (name + "_summary.csv"))
