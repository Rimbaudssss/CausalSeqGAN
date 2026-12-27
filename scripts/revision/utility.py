"""Forward prediction, conditional outcome synthesis and answer-only disclosure diagnostics."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits


def design(data, idx, answers):
    """Build one row for each target using information available by exposure completion."""
    row, t = np.nonzero(data["M"][idx])
    i = idx[row]
    categorical = np.column_stack([data["A"][i, t], data["T"][i, t]])
    history = np.zeros((len(i), 2))
    if data["name"] != "oulad":
        has_previous = t > 0
        history[has_previous, 0] = answers[row[has_previous], t[has_previous] - 1]
        history[:, 1] = has_previous
    return categorical, np.column_stack([data["X"][i], history]), answers[row, t]


def predict_real(data, train_y):
    train, test = data["train_idx"], data["test_idx"]
    a, x, y = design(data, train, train_y)
    av, xv, _ = design(data, test, data["Y"][test])
    if np.unique(y).size == 1:
        return np.full(len(av), float(y[0]))
    enc = OneHotEncoder(handle_unknown="ignore")
    fit = hstack([enc.fit_transform(a), x], format="csr")
    evaluate = hstack([enc.transform(av), xv], format="csr")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(C=1.0, max_iter=1000, tol=1e-7).fit(fit, y)
    return model.predict_proba(evaluate)[:, 1]


def auc_influence(y, p):
    """Two-sample AUC with half credit for ties and event-level linear contributions."""
    positive = y == 1
    pos, neg = np.sort(p[positive]), np.sort(p[~positive])
    if not len(pos) or not len(neg):
        return None, np.zeros(len(p))

    def below(values, q):
        return (np.searchsorted(values, q, "left") + np.searchsorted(values, q, "right")) / (
            2 * len(values)
        )

    pos_rate = below(neg, p[positive])
    neg_rate = 1 - below(pos, p[~positive])
    auc = float(pos_rate.mean())
    influence = np.empty(len(p))
    influence[positive] = (pos_rate - auc) / len(pos)
    influence[~positive] = (neg_rate - auc) / len(neg)
    return auc, influence


def resamples(n, seed, draws):
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 64):
        size = min(64, draws - start)
        ids = rng.integers(n, size=(size, n)) + np.arange(size)[:, None] * n
        yield np.bincount(ids.ravel(), minlength=size * n).reshape(size, n)


def intervals(points, draws):
    result = {}
    for name, point in points.items():
        result[name] = point
        lo = hi = None
        if point is not None and len(draws[name]):
            low, high = np.quantile(draws[name], [0.025, 0.975])
            lo, hi = float(np.clip(low, 0.0, 1.0)), float(np.clip(high, 0.0, 1.0))
        result[name + "_low"] = lo
        result[name + "_high"] = hi
    return result


def score(y, p, student, seed, n_boot):
    p = np.asarray(p, dtype=float)
    if p.shape != y.shape or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected one probability per valid response")
    groups, ix = np.unique(student, return_inverse=True)
    n = len(groups)
    count = np.bincount(ix)
    auc, inf = auc_influence(y, p)
    brier = np.bincount(ix, weights=(p - y) ** 2)
    bins = np.minimum(9, (p * 10).astype(int))
    residual = np.bincount(ix * 10 + bins, weights=p - y, minlength=n * 10).reshape(n, 10)
    summary = np.column_stack([count, np.bincount(ix, weights=inf), brier, residual])
    points = {
        "auc": auc,
        "brier": float(brier.sum() / len(y)),
        "ece": float(np.abs(residual.sum(axis=0)).sum() / len(y)),
    }
    draws = {key: [] for key in points}
    for weight in resamples(n, seed, n_boot):
        sample = weight @ summary
        if auc is not None:
            draws["auc"].extend(auc + sample[:, 1])
        draws["brier"].extend(sample[:, 2] / sample[:, 0])
        draws["ece"].extend(np.abs(sample[:, 3:]).sum(axis=1) / sample[:, 0])
    curve = []
    for b in range(10):
        take = bins == b
        curve.append(
            {
                "bin": b,
                "lower": b / 10,
                "upper": (b + 1) / 10,
                "observations": int(take.sum()),
                "students": len(np.unique(student[take])),
                "predicted": float(p[take].mean()) if take.any() else None,
                "observed": float(y[take].mean()) if take.any() else None,
            }
        )
    return intervals(points, draws), curve


def summaries(y):
    """Reuse the repository's masked six-dimensional answer embedding."""
    import torch

    from src.data import TrajectoryBatch
    from src.privacy.nn_distance import _embed

    answers = torch.as_tensor(y, dtype=torch.float32)
    mask = torch.ones_like(answers)
    empty = torch.empty((len(answers), 0))
    batch = TrajectoryBatch(empty, empty, empty, answers, mask, mask.sum(1).long())
    return _embed(batch, embed_space="y_only")


def collision_rates(train, synthetic, heldout):
    reference = set(map(tuple, train))
    return {
        key: sum(tuple(row) in reference for row in matrix) / len(matrix)
        for key, matrix in [("generated", synthetic), ("heldout", heldout)]
    }


def membership_score(queries, release):
    """Higher means closer to a released answer path. Inputs are binary, unpadded."""
    release = np.asarray(release, dtype="f")
    queries = np.asarray(queries, dtype="f")
    totals = release.sum(1)[None, :]
    nearest = []
    for start in range(0, len(queries), 128):
        block = queries[start : start + 128]
        distance = block.sum(1)[:, None] + totals - 2 * (block @ release.T)
        nearest.append(-distance.min(1))
    return np.concatenate(nearest)


def privacy(data, fake, seed, n_boot):
    train, test = data["train_idx"], data["test_idx"]
    if not data["M"][np.r_[train, test]].all():
        raise ValueError("DKT answer audit requires complete trajectories")
    if len(np.unique(data["learner_group"][np.r_[train, test]])) != len(train) + len(test):
        raise ValueError("DKT answer audit requires one trajectory per learner")
    real = data["Y"][train]
    hold = data["Y"][test]
    size = min(len(hold), len(real))
    rng = np.random.default_rng(seed)
    release = fake[rng.choice(len(real), size, replace=False)]
    comparison = hold[rng.choice(len(hold), size, replace=False)]
    matched = collision_rates(real, release, comparison)
    grouped = collision_rates(*map(summaries, (real, release, comparison)))
    members = real[rng.choice(len(real), size, replace=False)]
    labels = np.repeat([1, 0], size)
    scores = membership_score(np.concatenate([members, comparison]), fake)
    point, inf = auc_influence(labels, scores)
    draws = []
    for w in resamples(2 * size, seed + 1, n_boot):
        draws.extend(point + w @ inf)
    return {
        "reference_students": len(real),
        "comparison_per_group": size,
        "steps": real.shape[1],
        "answer_match": matched,
        "summary_match": grouped,
        "membership_release_size": len(fake),
        "membership": intervals({"auc": point}, {"auc": draws}),
        "seed": int(seed),
        "bootstrap": int(n_boot),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@threadpool_limits.wrap(limits=1)
def evaluate(data, fake, factual, out: Path, seed: int, n_boot: int):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = data["train_idx"], data["test_idx"]
    mask = data["M"].astype(bool)
    groups = data["learner_group"]
    if np.intersect1d(groups[train], groups[test]).size:
        raise ValueError("Students shared across utility train and test")
    if fake.shape != mask[train].shape or not np.isin(fake[mask[train]], [0, 1]).all():
        raise ValueError("Expected binary synthetic responses aligned with train_idx")
    if not np.isin(data["Y"][mask], [0, 1]).all() or np.any(np.diff(mask.astype(int), axis=1) > 0):
        raise ValueError("Expected right-padded binary real responses")
    y = data["Y"][test][mask[test]]
    student = groups[test][np.nonzero(mask[test])[0]]
    predictions = {
        "trtr": predict_real(data, data["Y"][train]),
        "tstr": predict_real(data, fake),
    }
    if factual is not None:
        if factual.shape != mask.shape:
            raise ValueError("Expected full factual probability matrix")
        predictions["factual"] = factual[test][mask[test]]
    metrics = {}
    bins = []
    for key, p in predictions.items():
        estimates, curve = score(y, p, student, seed, n_boot)
        metrics.update({key + "_" + name: v for name, v in estimates.items()})
        bins.extend(dict(source=key, **row) for row in curve)
    if factual is None:
        metrics.update(
            {
                "factual_" + k + s: None
                for k in ["auc", "brier", "ece"]
                for s in ["", "_low", "_high"]
            }
        )
    if data["name"] == "dkt":
        write_json(out / "privacy.json", privacy(data, fake, seed, n_boot))
    pd.DataFrame(bins).to_csv(out / "calibration.csv", index=False)
    write_json(
        out / "utility.json",
        {
            "dataset": str(data["name"]),
            "students": len(np.unique(student)),
            "responses": len(y),
            "training_responses": int(mask[train].sum()),
            "bootstrap": int(n_boot),
            "seed": int(seed),
            "lagged_answer": data["name"] != "oulad",
            **metrics,
        },
    )
    return metrics
