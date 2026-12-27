"""Verify held-out trials, pair all methods on identical folds, and report intervals."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.revision import rct
from scripts.revision.rct_scores import (
    BOOT_SEED,
    CELL,
    METRICS,
    TASK,
    aggregate,
    crossed_draws,
    experiment_draws,
    task_errors,
)

from .diagnostics import moments
from .train import BASE, DIAG, DIRECT, REFERENCE, SCRIPTS, SEEDS, endpoint, inputs, status

CONTROLS = [
    "difference_in_means",
    "ancova",
    "aipw",
    "tlearner_rf",
    "xlearner_rf",
    "rcgan",
    "crn",
    "vae",
    "diffusion",
    "timegan",
]
METHODS = [DIRECT] + CONTROLS + DIAG + ["scm_causal", "neural", "head", "crn_head", "vae_head"]
DRAWS = 10000


def validate_isolation(data):
    checks = []
    all_rows = []
    for name, (_, rows) in data.items():
        for outer in range(3):
            h = rows.fold.eq(outer)
            assert set(rows.loc[h, "student_id"]).isdisjoint(rows.loc[~h, "student_id"])
            changed = rows.copy()
            changed.loc[h, "normalized_student_learning"] += 100
            for c in ["assignment_completed", "condition", "y_binary"]:
                changed.loc[h, c] = 1 - changed.loc[h, c]
            y = endpoint(rows[h], rows[~h], name)
            assert y.ne(endpoint(changed[h], changed[~h], name)).any()
            for fit in range(3):
                primary = fit == outer
                tr, held, x, desc = inputs(rows, name, fit, primary)
                tr2, held2, x2, desc2 = inputs(changed, name, fit, primary)
                assert (
                    tr.equals(tr2)
                    and held.equals(held2)
                    and desc == desc2
                    and np.array_equal(x, x2)
                )
                if not primary:
                    fake = pd.Series(np.linspace(0.1, 0.9, len(held)), index=held.index)
                    a = moments(rows, fit, name, fake)
                    b = moments(changed, fit, name, fake)
                    pd.testing.assert_frame_equal(
                        a[a.outer.eq(outer)], b[b.outer.eq(outer)], check_exact=True
                    )
                checks.append(
                    dict(
                        dataset=name,
                        outer=outer,
                        fit=fit,
                        primary=primary,
                        training_rows=len(tr),
                        sentinel_changes=int(h.sum()),
                        heldout_overlap=0,
                        target_label_changed=True,
                        training_batch_equal=True,
                        masked_inputs_equal=True,
                    )
                )
            all_rows.append(
                rows.loc[
                    h, ["student_id", "experiment_id", "family", "task_key", "fold", "condition"]
                ].assign(dataset=name, y_binary=y)
            )
    assert len(checks) == 27
    rct.write_csv(BASE / "isolation_checks.csv", pd.DataFrame(checks))
    return pd.concat(all_rows, ignore_index=True)


def paired_inputs(rows):
    stamp = json.loads((BASE / "predictions_frozen.json").read_text())
    assert rct.digest(BASE / "sealed_arms.csv") == stamp["sha256"]
    assert rct.digest(BASE / "training_manifest.json") == stamp["manifest"]
    forecasts = pd.read_csv(BASE / "sealed_arms.csv", float_precision="round_trip")
    assert len(forecasts) == stamp["rows"] == 3186
    info = json.loads((REFERENCE / "complete.json").read_text())
    for filename, digest in info["checksums"].items():
        assert rct.digest(REFERENCE / filename) == digest
    rct.save_json(
        BASE / "matched_source.json",
        dict(source=str(REFERENCE), sha=info["checksums"]["fold_predictions.csv"]),
    )
    baseline = pd.read_csv(REFERENCE / "fold_predictions.csv", float_precision="round_trip")
    assert len(baseline) == 15930 and not baseline.participant_overlap.any()
    fields = ["dataset", "experiment_id", "independent_measure_pair", "dependent_measure"]
    mapping = pd.read_csv(REFERENCE / "mapping.csv")
    lookup = baseline[fields + ["task_key"]].drop_duplicates()
    mapping = mapping.merge(lookup, on=fields, validate="one_to_one")
    assert len(mapping) == 118 and mapping.corrected.ne(mapping.initial).sum() == 2
    meta = (
        rows[TASK + ["experiment_id", "family"]]
        .drop_duplicates()
        .sort_values(TASK)
        .reset_index(drop=True)
    )
    assert len(meta) == 118 and len(meta[["dataset", "experiment_id"]].drop_duplicates()) == 76
    assert meta.family.eq(
        mapping.set_index(TASK).loc[pd.MultiIndex.from_frame(meta[TASK]), "corrected"].to_numpy()
    ).all()
    cells = pd.MultiIndex.from_frame(rows[CELL].drop_duplicates().sort_values(CELL))
    assert len(cells) == 354 and len(rows) == 98113
    assert np.array_equal(cells.get_level_values("fold"), np.tile(range(3), 118))
    means = rows.groupby(CELL + ["condition"]).y_binary.agg(["mean", "size"]).unstack().loc[cells]
    truth = means["mean"].to_numpy().reshape(-1, 3, 2)
    sizes = means["size"].to_numpy().reshape(-1, 3, 2)
    assert np.isfinite(truth).all() and sizes.min() >= 8
    counts = sizes.sum(-1)
    training = sizes.sum(1, keepdims=True) - sizes
    for frame, names in (
        (
            baseline,
            {
                "n_train": training.sum(-1),
                "n_eval": counts,
                "n1_train": training[..., 1],
                "n1_eval": sizes[..., 1],
                "fold_true_value_t0": truth[..., 0],
                "fold_true_value_t1": truth[..., 1],
            },
        ),
        (forecasts, {"n": training.sum(-1), "treated": training[..., 1]}),
    ):
        for col, value in names.items():
            ref = pd.Series(value.ravel(), index=cells).loc[pd.MultiIndex.from_frame(frame[CELL])]
            np.testing.assert_allclose(frame[col], ref, atol=1.0e-12, rtol=0)
        z = frame.merge(meta, on=TASK, validate="many_to_one", suffixes=("", "_ref"))
        assert len(z) == len(frame) and z.experiment_id.eq(z.experiment_id_ref).all()
        if "family_ref" in z:
            assert z.family.eq(z.family_ref).all()
    baseline = baseline.rename(columns={"model_value_t0": "p0", "model_value_t1": "p1"})
    keys = CELL + ["seed", "model"]
    frame = pd.concat(
        [forecasts[keys + ["p0", "p1"]], baseline[keys + ["p0", "p1"]]], ignore_index=True
    )
    order = pd.MultiIndex.from_tuples(
        [(*c, s, m) for c in cells for s in SEEDS for m in METHODS], names=keys
    )
    assert not frame.duplicated(keys).any() and len(frame) == len(order)
    arms = (
        frame.set_index(keys)
        .loc[order, ["p0", "p1"]]
        .to_numpy()
        .reshape(118, 3, 3, len(METHODS), 2)
    )
    assert np.isfinite(arms).all() and (arms >= 0).all() and (arms <= 1).all()
    ref = pd.DataFrame(
        dict(y0=truth[..., 0].ravel(), y1=truth[..., 1].ravel(), n_eval=counts.ravel()), index=cells
    )
    rct.write_csv(
        BASE / "fold_predictions.csv", forecasts.merge(ref, on=CELL, validate="many_to_one")
    )
    return meta, cells, arms, truth, counts


def summaries(rows):
    meta, cells, arms, truth, counts = paired_inputs(rows)
    errors = task_errors(arms, truth, counts)
    task_frame = meta.loc[meta.index.repeat(len(SEEDS) * len(METHODS))].reset_index(drop=True)
    task_frame["seed"] = np.tile(np.repeat(SEEDS, len(METHODS)), len(meta))
    task_frame["model"] = np.tile(METHODS, len(meta) * len(SEEDS))
    task_frame[["ate_mae", "ate_mse", *METRICS[2:]]] = errors.reshape(-1, 4)
    rct.write_csv(BASE / "task_metrics.csv", task_frame)
    rng = np.random.default_rng(BOOT_SEED)
    sets, weights = {}, {}
    summaries, diagnostics, extra = [], [], []

    def emit(scope, group, part, point, draws, design="experiment"):
        estimates = point.mean(0)
        sd = point.std(0, ddof=1)
        ci = np.quantile(draws, [0.025, 0.975], axis=0)
        diff = estimates[:1] - estimates
        boot = draws[:, :1] - draws
        pair = np.quantile(boot, [0.025, 0.975], axis=0)
        se = boot.std(0, ddof=1)
        z = np.divide(boot - diff, se, out=np.zeros_like(boot), where=se > 1.0e-14)
        q = np.quantile(np.max(abs(z[:, 1:11]), axis=(1, 2)), 0.95)
        tag = dict(
            group=group,
            tasks=len(part),
            experiments=len(part[["dataset", "experiment_id"]].drop_duplicates()),
        )
        for i, model in enumerate(METHODS):
            for j, metric in enumerate(METRICS):
                record = dict(
                    **tag,
                    model=model,
                    metric=metric,
                    mean=estimates[i, j],
                    sd=sd[i, j],
                    diff=diff[i, j],
                    low=pair[0, i, j],
                    high=pair[1, i, j],
                    seed42=point[0, i, j],
                    seed43=point[1, i, j],
                    seed44=point[2, i, j],
                    ci_low=ci[0, i, j],
                    ci_high=ci[1, i, j],
                )
                if scope == "overall" and model in CONTROLS:
                    record.update(
                        simultaneous_40_low=diff[i, j] - q * se[i, j],
                        simultaneous_40_high=diff[i, j] + q * se[i, j],
                    )
                if scope in ("overall", "family") and design == "experiment":
                    summaries.append(record)
                else:
                    extra.append(dict(scope=scope, design=design, **record))
        a, b = [METHODS.index(t) for t in DIAG]
        lo, hi = np.quantile(draws[:, a] - draws[:, b], [0.025, 0.975], axis=0)
        for j, metric in enumerate(METRICS):
            diagnostics.append(
                dict(
                    scope=scope,
                    design=design,
                    **tag,
                    metric=metric,
                    csg_crossfit=estimates[a, j],
                    no_neural=estimates[b, j],
                    diff=estimates[a, j] - estimates[b, j],
                    low=lo[j],
                    high=hi[j],
                )
            )

    for field in ("dataset", "family", "dependent_measure"):
        if field == "dependent_measure":
            meta[field] = meta.task_key.str.split("||", regex=False).str[-1]
        for group, sub in meta.groupby(field, sort=True):
            idx = sub.index.to_numpy()
            matrix, n = experiment_draws(sub, DRAWS, rng)
            num = sub.groupby(["dataset", "experiment_id"]).task_key.transform("size").to_numpy()
            point = aggregate(errors[idx], 1 / (num * n))
            draws = aggregate(errors[idx], matrix).mean(1)
            emit(field, group, sub, point, draws)
            if field == "dataset":
                sets[group] = (point, draws)
                weights[group] = (idx, matrix)
    for excluded in [None, *sets]:
        pieces = [v for k, v in sets.items() if k != excluded]
        point, draws = [np.mean(v, axis=0) for v in zip(*pieces)]
        if excluded is None:
            emit("overall", "overall", meta, point, draws)
            status("crossed_bootstrap", completed=54, total=54, draws=DRAWS)
            crossed = crossed_draws(rows, cells, arms, weights, DRAWS)
            emit("overall", "overall", meta, point, crossed, "experiment_and_student")
        else:
            emit("omit_dataset", excluded, meta[meta.dataset.ne(excluded)], point, draws)
    tbl = pd.DataFrame(summaries)
    assert len(tbl) == 7 * len(METHODS) * 4
    assert np.isfinite(tbl[["mean", "sd", "diff", "low", "high", "ci_low", "ci_high"]]).all().all()
    rct.write_csv(BASE / "matched_summary.csv", tbl)
    rct.write_csv(BASE / "sensitivity.csv", pd.DataFrame(extra))
    rct.write_csv(BASE / "diagnostic_differences.csv", pd.DataFrame(diagnostics))
    return tbl


def verify(matched):
    idx = ["group", "metric", "model"]
    original = (
        pd.read_csv(REFERENCE / "metrics.csv")
        .query("scope in ['overall','family'] and design=='experiment'")
        .copy()
    )
    original.loc[original.scope == "overall", "group"] = "overall"
    original = original.set_index(idx)
    cols = ["mean", "sd"]
    np.testing.assert_allclose(
        matched.set_index(idx).loc[original.index, cols], original[cols], rtol=0, atol=1.0e-12
    )
    out = []
    for (group, metric), g in matched.groupby(["group", "metric"]):
        a = g.set_index("model")
        assert set(a.index) == set(METHODS)
        best = a.loc[CONTROLS, "mean"].idxmin()
        rank = a.loc[CONTROLS + [DIRECT], "mean"].rank(method="min")
        out.append(
            dict(
                group=group,
                metric=metric,
                candidate=a.at[DIRECT, "mean"],
                seed_sd=a.at[DIRECT, "sd"],
                previous_pipeline=a.at["scm_causal", "mean"],
                against_previous=a.at["scm_causal", "diff"],
                previous_ci_low=a.at["scm_causal", "low"],
                previous_ci_high=a.at["scm_causal", "high"],
                rank_vs_ten=int(rank[DIRECT]),
                comparator=best,
                best=a.at[best, "mean"],
                delta=a.at[best, "diff"],
                paired_low=a.at[best, "low"],
                paired_high=a.at[best, "high"],
                simultaneous_40_low=a.at[best, "simultaneous_40_low"],
                simultaneous_40_high=a.at[best, "simultaneous_40_high"],
            )
        )
    result = pd.DataFrame(out)
    assert len(result) == 28
    rct.write_csv(BASE / "matched_comparison.csv", result)
    print(result[result.group == "overall"].to_string(index=False), flush=True)


def run(data):
    rows = validate_isolation(data)
    status("scoring", completed=54, total=54)
    verify(summaries(rows))
    manifest = json.loads((BASE / "training_manifest.json").read_text())
    for field in ("code", "files"):
        assert all(rct.digest(Path(k)) == v for k, v in manifest[field].items())
    files = [
        *BASE.glob("*.csv"),
        *[
            BASE / name
            for name in (
                "fit_complete.json",
                "training_manifest.json",
                "matched_source.json",
                "predictions_frozen.json",
            )
        ],
    ]
    rct.save_json(
        BASE / "complete.json",
        dict(
            checksums={f.name: rct.digest(f) for f in files},
            scorer={
                str(f): rct.digest(f)
                for f in [SCRIPTS / "evaluate.py", Path("scripts/revision/rct_scores.py")]
            },
            primary=DIRECT,
            diagnostics=DIAG,
            rows=98113,
            tasks=118,
            experiments=76,
            training_runs=54,
            draws=DRAWS,
        ),
    )
