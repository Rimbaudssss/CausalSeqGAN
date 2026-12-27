"""Direct value estimators for the three-action budget experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.sparse import csr_matrix, hstack
from threadpoolctl import threadpool_limits

from scripts.revision.irt import BUDGET, budget_action

K = 20
BUDGET_LIMIT = 10
CLIPS = (5, 10, 20, np.inf)


def history(actions, outcomes):
    """Summaries at the decision instant. Budget is debited on the logged path."""
    n, steps = actions.shape
    spent = np.zeros(n, dtype=int)
    errors = np.zeros(n, dtype=int)
    correct = np.zeros(n)
    hints = np.zeros(n)
    examples = np.zeros(n)
    policy = np.empty((n, steps, len(BUDGET)), dtype=np.int64)
    features = []
    for t in range(steps):
        left = np.maximum(0, BUDGET_LIMIT - spent)
        for p in range(len(BUDGET)):
            policy[:, t, p] = budget_action(p, t, errors, left)
        scale = max(t, 1)
        previous = actions[:, t - 1] if t else np.full(n, -1)
        features.append(
            np.column_stack(
                [
                    correct / scale,
                    errors > 0,
                    errors >= 2,
                    np.minimum(errors, 5) / 5,
                    hints / scale,
                    examples / scale,
                    previous == 1,
                    previous == 2,
                    left / BUDGET_LIMIT,
                    left == 0,
                    left == 1,
                ]
            )
        )
        spent += actions[:, t]
        errors = (errors + 1) * (outcomes[:, t] == 0)
        correct += outcomes[:, t]
        hints += actions[:, t] == 1
        examples += actions[:, t] == 2
    return features, policy


def design(x, item, past):
    baseline = np.column_stack([np.ones(len(x)), x])
    columns = item[:, None] * baseline.shape[1] + np.arange(baseline.shape[1])
    item_interactions = csr_matrix(
        (baseline.ravel(), columns.ravel(), np.arange(len(x) + 1) * baseline.shape[1]),
        shape=(len(x), 50 * baseline.shape[1]),
    )
    return hstack([csr_matrix(np.column_stack([baseline, past])), item_interactions], format="csr")


def recursion(x, item, actions, outcomes, past, policy, n_train):
    """Estimate each policy's remaining reward by backward outcome regression."""
    n, steps = actions.shape
    future = np.zeros((n, len(BUDGET)))
    estimates = np.empty((n - n_train, steps + 1, len(BUDGET)))
    estimates[:, -1, :] = 0
    for t in reversed(range(steps)):
        features = design(x, item[:, t], past[t])
        target = outcomes[:n_train, t, None] + future[:n_train]
        remaining = np.empty_like(future)
        for arm in range(3):
            ids = np.flatnonzero(actions[:n_train, t] == arm)
            if not len(ids):
                raise ValueError(f"No training data for action {arm} at step {t}")
            z = features[ids]
            gram = (z.T @ z).toarray()
            gram.flat[:: gram.shape[0] + 1] += 5.0
            gram[0, 0] -= 5.0
            coef = solve(gram, z.T @ target[ids], assume_a="pos")
            mask = policy[:, t] == arm
            prediction = features @ coef
            remaining[mask] = prediction[mask]
        future = np.clip(remaining, 0.0, steps - t)
        estimates[:, t] = future[n_train:]
    return estimates


def prefix_weights(actions, policy, props, clip):
    """Cumulative on-policy matches, with the cap applied before normalisation."""
    actual = np.take_along_axis(props, actions[..., None], axis=-1)[..., 0]
    log_ratio = -np.cumsum(np.log(actual), axis=1)
    matched = np.logical_and.accumulate(actions[..., None] == policy, axis=1)
    capped = np.minimum(log_ratio, np.log(clip))
    logs = np.where(matched, capped[..., None], -np.inf)
    offset = np.max(logs, axis=0)
    weights = np.exp(logs - np.where(np.isfinite(offset), offset, 0))
    norm = weights.sum(axis=0)
    weights /= np.where(norm > 0, norm, 1)
    squares = (weights**2).sum(axis=0)
    ess = np.divide(1, squares, out=np.zeros_like(squares), where=squares > 0)
    count = matched.sum(axis=0)
    supported = (count >= 30) & (ess >= 30 - 1e-10) & (ess / len(actions) >= 0.01 - 1e-12)
    clipped = (matched & (log_ratio[..., None] > np.log(clip))).sum(axis=0)
    return weights, count, ess, supported, clipped


def ratio_scores(weights, values):
    """Linearised per-student scores for self-normalised, stepwise means."""
    mean = (weights * values).sum(axis=0)
    return (mean + len(weights) * weights * (values - mean)).mean(axis=1)


def _validate(data, props):
    train, test = (np.asarray(data[key]) for key in ("train_idx", "test_idx"))
    idx = np.concatenate([train, test])
    if not len(train) or not len(test) or len(np.unique(idx)) != len(idx):
        raise ValueError("Expected disjoint nonempty training and test students")
    if "learner_group" in data:
        ids = np.asarray(data["learner_group"])
        if np.intersect1d(ids[train], ids[test]).size:
            raise ValueError("Training and test students overlap")
    if props.ndim != 3 or props.shape[0] != len(test) or props.shape[1] < K or props.shape[2] != 3:
        raise ValueError("Expected test propensities [students, steps, 3]")
    if (
        not np.isfinite(props).all()
        or (props <= 0).any()
        or (props > 1).any()
        or not np.allclose(props.sum(axis=-1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid behaviour probabilities")
    x = np.asarray(data["X"])[idx].astype(float)
    item, actions, y, mask = (np.asarray(data[k])[idx, :K] for k in ("A", "T", "Y", "M"))
    if mask.shape != (len(idx), K) or not np.all(mask == 1):
        raise ValueError("The budget experiment requires 20 fully observed steps")
    if not np.isin(actions, [0, 1, 2]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected three actions and binary outcomes")
    if not np.isin(item, np.arange(50)).all() or not np.isfinite(x).all():
        raise ValueError("Invalid IRT item or student feature")
    return len(train), x, item.astype(int), actions.astype(int), y.astype(float)


def evaluate(data, props, out, seed):
    """Evaluate four fixed policies on the held-out cohort, in BUDGET order."""
    props = np.asarray(props, dtype=float)
    n, x, item, actions, y = _validate(data, props)
    past, policy = history(actions, y)
    with threadpool_limits(limits=1):
        v = recursion(x, item, actions, y, past, policy, n)
    estimates = {"g_computation": v[:, 0] / K}
    reward = y[n:, :, None]
    residual = reward + v[:, 1:] - v[:, :-1]
    diagnostics, summaries = [], []
    for clip in CLIPS:
        w, count, ess, ok, clipped = prefix_weights(actions[n:], policy[n:], props[:, :K], clip)
        ipw = ratio_scores(w, reward)
        dr = estimates["g_computation"] + ratio_scores(w, residual)
        if clip == 10 and ok.all():
            estimates.update(ipw=ipw, dr=dr)
        for p, name in enumerate(BUDGET):
            info = dict(seed=seed, clip=clip, policy=name)
            for t in range(K):
                diagnostics.append(
                    dict(
                        **info,
                        step=t + 1,
                        n_test=len(w),
                        matched=count[t, p],
                        ess=ess[t, p],
                        normalized_ess=ess[t, p] / len(w),
                        clipped=clipped[t, p],
                        supported=ok[t, p],
                        prefix_supported=ok[: t + 1, p].all(),
                    )
                )
            eligible = ok[:, p].all()
            summaries.append(
                dict(
                    **info,
                    supported=eligible,
                    all_policies_supported=ok.all(),
                    supported_horizon=np.logical_and.accumulate(ok[:, p]).sum(),
                    g_computation=estimates["g_computation"][:, p].mean(),
                    ipw=ipw[:, p].mean() if eligible else np.nan,
                    dr=dr[:, p].mean() if eligible else np.nan,
                )
            )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for filename, records in (("direct_support", diagnostics), ("direct_values", summaries)):
        path = out / f"{filename}.csv"
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(path)
    return estimates
