"""Student-cluster inference conditional on fitted out-of-fold forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import CAUSALSEQGAN_NAME

from .longitudinal_data import CONFIG, require


def cluster_weights(subjects, draws):
    ids, idx = np.unique(subjects, return_inverse=True)
    rng = np.random.default_rng(CONFIG["split_seed"])
    weights = np.ones((draws + 1, len(ids)), dtype=np.int16)
    probs = np.ones(len(ids)) / len(ids)
    for i in range(1, draws + 1, 64):
        weights[i : i + 64] = rng.multinomial(len(ids), probs, size=len(weights[i : i + 64]))
    return weights[:, idx]


def interval(name, values):
    require(np.isfinite(values).all(), f"Invalid cluster statistic {name}")
    lo, hi = np.quantile(values[1:], [0.025, 0.975])
    return {name: values[0], name + "_lo": lo, name + "_hi": hi}


def save(out, filename, records):
    tmp = out / (filename + ".tmp")
    pd.DataFrame(records).to_csv(tmp, index=False)
    tmp.replace(out / (filename + ".csv"))


def coverage(p, weights):
    """Denominators for observed success and bounds for unavailable latent responses."""
    rows, contrasts = [], []
    for k in range(p.y.shape[1]):
        summaries = []
        for z in (0, 1):
            at_risk = (p.arm == z) & p.design[:, k]
            reached = p.reached[at_risk, k]
            scored = p.scored[at_risk, k]
            y = p.y[at_risk, k]
            cum = p.y[at_risk, : k + 1].sum(1)
            w = weights[:, at_risk]
            values = w @ np.column_stack([reached, scored, y, cum, y + ~scored])
            reach, response, success, count, upper = (values / w.sum(1, keepdims=True)).T
            cond = success / response
            summaries.append(
                dict(
                    reach=reach,
                    response=response,
                    recorded_correct=success,
                    responding_mean=cond,
                    cumulative_count=count,
                    upper=upper,
                )
            )
            row = dict(
                experiment=p.name,
                k=k + 1,
                arm=z,
                total=(p.arm == z).sum(),
                eligible=at_risk.sum(),
                by_design_excluded=((p.arm == z) & ~p.design[:, k]).sum(),
                no_record=(~reached).sum(),
                unscored=(reached & ~scored).sum(),
                scored=scored.sum(),
                correct=int(y.sum()),
                missing_response_lower=success[0],
                missing_response_upper=upper[0],
            )
            for metric, array in summaries[-1].items():
                if metric != "upper":
                    row.update(interval(metric, array))
            rows.append(row)
        a, b = summaries
        diff = dict(
            experiment=p.name,
            k=k + 1,
            missing_response_lower=b["recorded_correct"][0] - a["upper"][0],
            missing_response_upper=b["upper"][0] - a["recorded_correct"][0],
        )
        for metric in a:
            if metric != "upper":
                diff.update(interval(metric, b[metric] - a[metric]))
        contrasts.append(diff)
    return rows, contrasts


def centered_fit(x, z, y, student):
    """Constant nominal p=1/2 implies unit stabilization weights."""
    design = np.column_stack([np.ones(len(x)), x, z - 0.5])
    inverse = np.linalg.pinv(design)
    beta = inverse @ y
    leverage = inverse[-1]
    require(np.isclose(leverage @ design[:, -1], 1), "Unidentified assignment coefficient")
    groups, idx = np.unique(student, return_inverse=True)
    score = np.bincount(idx, weights=leverage * (y - design @ beta))
    correction = (
        (len(y) - 1) / (len(y) - np.linalg.matrix_rank(design)) * len(groups) / (len(groups) - 1)
    )
    se = np.sqrt((score @ score) * correction)
    return dict(
        estimate=beta[-1],
        se=se,
        lo=beta[-1] - 1.96 * se,
        hi=beta[-1] + 1.96 * se,
        students=len(groups),
        decisions=len(z),
        exposed=z.sum(),
        observed_frequency=z.mean(),
    )


def associations(p):
    rows = []
    windows = {
        "available": np.ones(len(p.y), bool),
        "complete_three_days": p.observed[:, 2],
        "days_1_to_10": p.x[:, 0] <= 10,
        "previous_day_opened": p.x[:, 5] == 1,
    }
    for k in range(3):
        for sample, eligible in windows.items():
            use = p.observed[:, k] & eligible
            responses = {"day": p.y[use, k]}
            if k:
                responses["any_in_window"] = p.y[use, : k + 1].max(1)
            for target, y in responses.items():
                stats = centered_fit(p.x[use], p.arm[use], y, p.subject[use])
                rows.append(dict(k=k + 1, sample=sample, target=target, **stats))
    return rows


def describe(panels, endpoint, output, weights):
    records, contrasts, folds = [], [], []
    for p, w in zip(panels, weights):
        arm_rows, diff_rows = coverage(p, w)
        records.extend(arm_rows)
        contrasts.extend(diff_rows)
        f = p.folds
        for i in range(3):
            for z in (0, 1):
                idx = (f == i) & (p.arm == z)
                folds.append(
                    dict(
                        experiment=p.name,
                        fold=i,
                        arm=z,
                        units=idx.sum(),
                        students=np.unique(p.subject[idx]).size,
                        scored_steps=p.scored[idx].sum(),
                    )
                )
    save(output, endpoint + "_folds", folds)
    if endpoint == "e8":

        def relabel(row):
            return {k.replace("correct", "learning"): v for k, v in row.items()}

        records = [relabel(r) for r in records]
        contrasts = [relabel(r) for r in contrasts]
    save(output, endpoint + "_arms", records)
    save(output, endpoint + "_contrasts", contrasts)
    if endpoint == "e8":
        save(output, "e8_centered_associations", associations(panels[0]))


def _rank_summary(methods, metric, seed_metrics, subset):
    values = np.stack([seed_metrics[m].mean(axis=0) for m in methods], axis=1)
    main = values[:, list(methods).index(CAUSALSEQGAN_NAME)]
    rows = []
    for i, name in enumerate(methods):
        estimates = seed_metrics[name][:, 0]
        rows.append(
            dict(
                subset=subset,
                method=name,
                metric=metric,
                seeds=len(estimates),
                seed_sd=estimates.std(ddof=1) if len(estimates) > 1 else np.nan,
                rank=1 + int((values[0] < values[0, i]).sum()),
                **interval("mean", values[:, i]),
                **interval("CausalSeqGAN_minus_method", main - values[:, i]),
            )
        )
    return rows


def _fold_arrays(p, w, test, pred):
    arm = p.arm[test]
    counts = w.sum(1)
    by_arm = []
    for z in (0, 1):
        wz = w[:, arm == z]
        by_arm.append((wz @ p.y[test][arm == z]) / wz.sum(1, keepdims=True))
    truth = by_arm[1] - by_arm[0]
    estimates = {}
    for name, y in pred.items():
        diff = (y[..., 1] - y[..., 0])[:, test]
        estimates[name] = (w @ diff) / counts[:, None]
    return counts, truth, estimates


def score_trials(panels, predictions, weights, output):
    fold_rows, points, metrics, overall = [], [], {}, []
    for p, w in zip(panels, weights):
        f = p.folds
        methods = predictions[p.name]
        parts = [_fold_arrays(p, w[:, f == i], f == i, methods) for i in range(3)]
        totals = sum(part[0] for part in parts)
        metrics[p.name] = {}
        for name in methods:
            for i, (_, ref, model) in enumerate(parts):
                for j, pred in enumerate(model[name]):
                    for k, eff in enumerate(pred[0]):
                        fold_rows.append(
                            dict(
                                experiment=p.name,
                                fold=i,
                                method=name,
                                k=k + 1,
                                seed=CONFIG["model_seeds"][j] if len(model[name]) > 1 else None,
                                reference=ref[0, k],
                                estimate=eff,
                                error=eff - ref[0, k],
                            )
                        )

            def weighted(func):
                return sum(
                    (n / totals)[:, None] * func(model[name], ref) for n, ref, model in parts
                )

            ae = weighted(lambda y, r: np.abs(y - r))
            rmse = weighted(lambda y, r: np.sqrt(np.mean((y - r) ** 2, axis=-1, keepdims=True)))
            cumulative = weighted(lambda y, r: np.abs(np.cumsum(y - r, axis=-1)))
            predicted = weighted(lambda y, r: y)
            metrics[p.name][name] = dict(
                curve_rmse=rmse[:, :, 0],
                step_mae=ae.mean(-1),
                final_cumulative_ae=cumulative[:, :, -1],
            )
            for k in range(p.y.shape[1]):
                points.append(
                    dict(
                        experiment=p.name,
                        k=k + 1,
                        method=name,
                        **interval("estimate", predicted[:, :, k].mean(0)),
                        **interval("absolute_error", ae[:, :, k].mean(0)),
                        **interval("cumulative_absolute_error", cumulative[:, :, k].mean(0)),
                    )
                )
        for key in ("curve_rmse", "step_mae", "final_cumulative_ae"):
            values = {m: metrics[p.name][m][key] for m in methods}
            overall.extend(_rank_summary(methods, key, values, p.name))
    clean = pd.read_csv(output / "e7_eligibility.csv")
    flagged = set(clean.loc[clean.broken_video.eq(True), "experiment"])
    for label, trials in (
        ("all", list(metrics)),
        ("no_broken_video", [e for e in metrics if e not in flagged]),
    ):
        for key in ("curve_rmse", "step_mae", "final_cumulative_ae"):
            values = {m: np.mean([metrics[e][m][key] for e in trials], axis=0) for m in methods}
            overall.extend(_rank_summary(methods, key, values, label))
    save(output, "e7_fold_effects", fold_rows)
    save(output, "e7_step_errors", points)
    save(output, "e7_summary", overall)


def score_days(p, pred, w, output):
    summary, seeds = [], []
    for k in range(3):
        use = p.observed[:, k]
        y, z = p.y[use, k], p.arm[use]
        weights = w[:, use] / w[:, use].sum(1, keepdims=True)
        losses = {}
        for name, forecasts in pred.items():
            expected = forecasts[:, use, k, :]
            actual = expected[:, np.arange(len(z)), z].clip(0, 1)
            losses[name] = (actual - y) ** 2 @ weights.T
            contrast = (expected[:, :, 1] - expected[:, :, 0]) @ weights.T
            for j, probs in enumerate(actual):
                seeds.append(
                    dict(
                        k=k + 1,
                        method=name,
                        seed=CONFIG["model_seeds"][j] if len(actual) > 1 else None,
                        decisions=len(z),
                        auc=roc_auc_score(y, probs),
                        brier=losses[name][j, 0],
                        **interval("predicted_response_difference", contrast[j]),
                    )
                )
        summary.extend(_rank_summary(pred, "brier", losses, f"day_plus_{k + 1}"))
    save(output, "e8_seed_predictions", seeds)
    save(output, "e8_summary", summary)
