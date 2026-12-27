"""Paired RCT summaries on fixed predictions with two cluster resampling designs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.eval.rct_benchmark import LABELS, MODEL_ORDER
from src.interventions import intervention_family

LABELS_ALL = LABELS | {
    "neural": "CausalSeqGAN (neural only)",
    "head": "Statistical head only",
    "crn_head": "CRN + same head",
    "vae_head": "VAE + same head",
}
MODELS = list(LABELS_ALL)
METRICS = ["ate_mae", "ate_rmse", "policy_value_error", "policy_regret"]
TASK = ["dataset", "task_key"]
CELL = TASK + ["fold"]
BOOT_SEED = 20261225


def write_csv(path, frame):
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def task_errors(arms, truth, counts):
    """Fold errors before aggregation. Inputs indexed by task, fold, seed, method, arm."""
    a, b = arms[..., 0], arms[..., 1]
    y0, y1 = truth[..., 0, None, None], truth[..., 1, None, None]
    diff = (b - a) - (y1 - y0)
    selected = np.where(b >= a, y1, y0)
    losses = np.stack(
        [abs(diff), diff**2, abs(np.maximum(a, b) - selected), np.maximum(y0, y1) - selected],
        axis=-1,
    )
    weights = counts / counts.sum(axis=-1, keepdims=True)
    return (losses * weights[..., None, None, None]).sum(axis=-4)


def aggregate(values, weights):
    """Weight tasks within one reporting stratum, then take the RMSE root per seed."""
    scores = np.einsum("...i,...ismk->...smk", weights, values)
    scores[..., 1] = np.sqrt(scores[..., 1])
    return scores


def experiment_draws(meta, draws, rng):
    codes, keys = pd.factorize(pd.MultiIndex.from_frame(meta[["dataset", "experiment_id"]]))
    n = len(keys)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
    return counts[:, codes] / (n * np.bincount(codes)[codes]), n


def student_matrices(rows, cells):
    codes, ids = pd.factorize(pd.MultiIndex.from_frame(rows[["dataset", "student_id"]]))
    positions = cells.get_indexer(pd.MultiIndex.from_frame(rows[CELL]))
    if (positions < 0).any():
        raise ValueError("Unexpected evaluation row")
    index = 2 * positions + rows.condition.to_numpy(int)
    shape = (2 * len(cells), len(ids))
    return tuple(
        csr_matrix((v, (index, codes)), shape=shape)
        for v in (np.ones(len(rows)), rows.y_binary.to_numpy(float))
    )


def crossed_draws(rows, cells, arms, weights, draws):
    matrix, outcomes = student_matrices(rows, cells)
    rng = np.random.default_rng(BOOT_SEED + 1)
    values = []
    for start in range(0, draws, 32):
        end = min(start + 32, draws)
        multipliers = rng.exponential(size=(matrix.shape[1], end - start))
        counts = (matrix @ multipliers).T.reshape(-1, len(arms), 3, 2)
        sums = (outcomes @ multipliers).T.reshape(counts.shape)
        errors = task_errors(arms, sums / counts, counts.sum(-1))
        block = [aggregate(errors[:, idx], w[start:end]) for idx, w in weights.values()]
        values.append(np.mean(block, axis=0).mean(axis=1))
    return np.concatenate(values)


def report(scope, group, scores, draws, meta, seeds, design):
    n_exp = meta[["dataset", "experiment_id"]].drop_duplicates().shape[0]
    info = dict(scope=scope, group=group, design=design, tasks=len(meta), experiments=n_exp)
    point = scores.mean(axis=0)
    sd = scores.std(axis=0, ddof=1) if len(seeds) > 1 else np.full_like(point, np.nan)
    delta = point[:1] - point
    diff = draws[:, :1] - draws
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    dl, dh = np.quantile(diff, [0.025, 0.975], axis=0)
    se = diff.std(axis=0, ddof=1)
    z = np.divide(diff - delta, se, out=np.zeros_like(diff), where=se > 1e-14)
    records, seed_records = [], []
    for i, model in enumerate(MODELS):
        tags = dict(**info, model=model, label=LABELS_ALL[model])
        for j, metric in enumerate(METRICS):
            row = dict(
                **tags,
                metric=metric,
                mean=point[i, j],
                sd=sd[i, j],
                ci_low=low[i, j],
                ci_high=high[i, j],
                full_minus_method=delta[i, j],
                paired_low=dl[i, j],
                paired_high=dh[i, j],
            )
            if scope == "overall" and i > 0:
                for n in [len(MODEL_ORDER), len(MODELS)]:
                    if i >= n:
                        continue
                    q = np.quantile(np.max(abs(z[:, 1:n]), axis=(1, 2)), 0.95)
                    size = (n - 1) * len(METRICS)
                    row[f"simultaneous_{size}_low"] = delta[i, j] - q * se[i, j]
                    row[f"simultaneous_{size}_high"] = delta[i, j] + q * se[i, j]
            records.append(row)
        if design == "experiment":
            for seed, values in zip(seeds, scores[:, i]):
                seed_records.append(dict(**tags, seed=seed, **dict(zip(METRICS, values))))
    return records, seed_records


def analyse(folds, rows, output, seeds, draws):
    cells = pd.MultiIndex.from_frame(folds[CELL].drop_duplicates().sort_values(CELL))
    keys = CELL + ["seed", "model"]
    indexed = folds.set_index(keys)
    order = pd.MultiIndex.from_tuples(
        [(*c, s, m) for c in cells for s in seeds for m in MODELS], names=keys
    )
    if (
        not indexed.index.is_unique
        or len(order) != len(indexed)
        or not order.isin(indexed.index).all()
    ):
        raise ValueError("Incomplete or duplicated method, task, seed or fold")
    aligned = indexed.reindex(order)
    arms = aligned[["model_value_t0", "model_value_t1"]].to_numpy(float)
    if not np.isfinite(arms).all() or ((arms < 0) | (arms > 1)).any():
        raise ValueError("Invalid probabilities")
    arms = arms.reshape(-1, 3, len(seeds), len(MODELS), 2)
    metadata = folds.drop_duplicates(CELL).set_index(CELL).loc[cells].reset_index()
    meta = metadata[TASK + ["experiment_id", "independent_measure_pair", "dependent_measure"]]
    meta = meta.drop_duplicates().reset_index(drop=True)
    meta["family"] = meta.independent_measure_pair.map(intervention_family)
    if (
        len(cells) != len(meta) * 3
        or not (metadata.fold.to_numpy() == np.tile(range(3), len(meta))).all()
    ):
        raise ValueError("Expected three folds for every task")
    ref = (
        rows.astype({"y_binary": np.float64})
        .groupby(CELL + ["condition"])
        .y_binary.agg(["mean", "size"])
        .unstack()
        .loc[cells]
    )
    truth = ref["mean"].to_numpy().reshape(-1, 3, 2)
    counts = ref["size"].to_numpy().sum(axis=1).reshape(-1, 3)
    if not np.isfinite(truth).all() or len(rows) != counts.sum():
        raise ValueError("Incomplete arm references")
    for field, expected in [
        ("n_eval", counts),
        ("fold_true_value_t0", truth[..., 0]),
        ("fold_true_value_t1", truth[..., 1]),
    ]:
        value = aligned[field].to_numpy().reshape(len(meta), 3, -1)
        if not np.allclose(value, expected[..., None], atol=1e-12, rtol=0):
            raise ValueError(f"Inconsistent {field}")
    errors = task_errors(arms, truth, counts)
    task_frame = meta.loc[meta.index.repeat(len(seeds) * len(MODELS))].reset_index(drop=True)
    task_frame["seed"] = np.tile(np.repeat(seeds, len(MODELS)), len(meta))
    task_frame["model"] = np.tile(MODELS, len(meta) * len(seeds))
    task_frame["label"] = task_frame.model.map(LABELS_ALL)
    task_frame[["ate_mae", "ate_mse", *METRICS[2:]]] = errors.reshape(-1, 4)
    write_csv(output / "task_metrics.csv", task_frame)
    rng = np.random.default_rng(BOOT_SEED)
    records, per_seed = [], []
    sources, weights = {}, {}

    def emit(scope, group, scores, repetitions, sub, design="experiment"):
        summary, by_seed = report(scope, group, scores, repetitions, sub, seeds, design)
        records.extend(summary)
        per_seed.extend(by_seed)

    for field in ["dataset", "family", "dependent_measure"]:
        for group, sub in meta.groupby(field, sort=True):
            idx = sub.index.to_numpy()
            matrix, n = experiment_draws(sub, draws, rng)
            counts = sub.groupby(["dataset", "experiment_id"]).task_key.transform("size")
            scores = aggregate(errors[idx], 1 / (counts.to_numpy() * n))
            samples = aggregate(errors[idx], matrix).mean(axis=1)
            emit(field, group, scores, samples, sub)
            if field == "dataset":
                sources[group] = (scores, samples)
                weights[group] = (idx, matrix)
    for skip in [None, *sources]:
        subset = [v for key, v in sources.items() if key != skip]
        if not subset:
            continue
        scores, samples = [np.mean(v, axis=0) for v in zip(*subset)]
        if skip is None:
            emit("overall", "all", scores, samples, meta)
            crossed = crossed_draws(rows, cells, arms, weights, draws)
            emit("overall", "all", scores, crossed, meta, "experiment_and_student")
        else:
            emit("omit_dataset", skip, scores, samples, meta[meta.dataset.ne(skip)])
    write_csv(output / "seed_metrics.csv", pd.DataFrame(per_seed))
    results = pd.DataFrame(records)
    if (
        not np.isfinite(results[["mean", "ci_low", "ci_high", "paired_low", "paired_high"]])
        .all()
        .all()
    ):
        raise ValueError("Nonfinite evaluation result")
    write_csv(output / "metrics.csv", results)
    write_csv(output / "overall.csv", results[results.scope.eq("overall")])
