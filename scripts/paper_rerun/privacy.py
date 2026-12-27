"""Synthetic-cohort membership diagnostics with access to conditional model outputs.

The release-only audit scores the nearest generated answer string by Hamming distance.
This audit queries the fitted generator with a candidate's X, A, T and mask. An attacker
with known membership examples learns to classify reconstruction loss and confidence.
The confidence intervals condition on both fitted models and the simulated responses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scripts.revision import fit, simulation, utility


def _features(y, p):
    if y.shape != p.shape or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid reconstruction probabilities")
    p = p.astype(np.float64)
    loss = -np.log(np.where(y == 1, p, 1 - p) + 1e-6)
    return np.column_stack([loss.mean(axis=1), np.abs(p - 0.5).mean(axis=1)])


def _split(n, seed):
    """Separate 70/30 attack fit and evaluation sets within each membership class."""
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(n), n + rng.permutation(n)])
    k = (7 * n) // 10
    return order[:, :k].ravel(), order[:, k:].ravel()


def _attack_metrics(y, scores, seed, reps):
    """Exact tie-aware AUC from the positive and negative counts at each score."""
    levels, index = np.unique(scores, return_inverse=True)
    pos, neg = index[y == 1], index[y == 0]
    rng = np.random.default_rng(seed)

    def histogram(ids, rows):
        sample = rng.choice(ids, size=(rows, len(ids)), replace=True)
        sample += np.arange(rows)[:, None] * len(levels)
        return np.bincount(sample.ravel(), minlength=rows * len(levels)).reshape(rows, -1)

    def metrics(a, b):
        wins = (a * (np.cumsum(b, axis=1) - 0.5 * b)).sum(axis=1)
        auc = wins / (len(pos) * len(neg))
        tpr = a[:, levels >= 0.5].sum(axis=1) / len(pos)
        tnr = b[:, levels < 0.5].sum(axis=1) / len(neg)
        return np.column_stack((auc, (tpr + tnr) / 2))

    point = metrics(
        np.bincount(pos, minlength=len(levels))[None],
        np.bincount(neg, minlength=len(levels))[None],
    )[0]
    batches = []
    for start in range(0, reps, 64):
        rows = min(64, reps - start)
        batches.append(metrics(histogram(pos, rows), histogram(neg, rows)))
    keys = ["attack_auc", "attack_balanced_acc"]
    return utility.intervals(dict(zip(keys, point)), dict(zip(keys, np.concatenate(batches).T)))


@threadpool_limits.wrap(limits=2)
def evaluate(model, data, out, seed, device, smoke=False):
    """Save privacy.json for a fitted DKT or binary IRT model, without student records."""
    name = data["name"]
    if name not in {"dkt", "binary_0_711", "binary_0_712", "binary_0_713"}:
        raise ValueError("This audit is limited to DKT and the three binary IRT cohorts")
    train, test = data["train_idx"], data["test_idx"]
    ids = np.concatenate([train, data["val_idx"], test])
    if len(np.unique(data["learner_group"][ids])) != len(ids):
        raise ValueError("Expected distinct students across all partitions")
    if not np.all(data["M"][ids] == 1) or not np.isin(data["Y"][ids], [0, 1]).all():
        raise ValueError("The audit requires complete binary trajectories")

    seed = int(seed)
    n = min(len(train), len(test), 128 if smoke else 4000)
    if n < 4:
        raise ValueError("Too few candidates for an independent attack split")
    reps = 20 if smoke else 1000
    streams = np.random.SeedSequence(seed).generate_state(5).tolist()
    rng = np.random.default_rng(streams[0])
    members = rng.choice(train, size=n, replace=False)
    heldout = rng.choice(test, size=n, replace=False)
    candidates = np.concatenate([members, heldout])
    membership = np.repeat([1, 0], n)
    order = rng.permutation(2 * n)
    conditions = {k: data[k] for k in ("X", "A", "T", "M")}
    p, _ = simulation.simulate(
        model, conditions, candidates[order], device, 1, streams[1], causal=False
    )
    x = _features(data["Y"][candidates], p[np.argsort(order)])
    attack_fit, attack_eval = _split(n, streams[2])
    classifier = LogisticRegression(class_weight="balanced", max_iter=500, tol=1e-8)
    classifier.fit(x[attack_fit], membership[attack_fit])
    scores = classifier.predict_proba(x[attack_eval])[:, 1]
    metrics = _attack_metrics(membership[attack_eval], scores, streams[3], reps)

    generated, _ = simulation.simulate(
        model, conditions, members, device, 1, streams[4], causal=False, sample=True
    )
    if generated.shape != data["Y"][members].shape or not np.isin(generated, [0, 1]).all():
        raise ValueError("Expected one synthetic binary trajectory per training condition")
    sequences = (data["Y"][train], generated, data["Y"][heldout])
    result = {
        "dataset": name,
        "model": model.name,
        "seed": seed,
        "smoke": bool(smoke),
        "steps": data["Y"].shape[1],
        "reference_students": len(train),
        "comparison_per_group": n,
        "queries_per_group": n,
        "attack_fit_per_group": len(attack_fit) // 2,
        "attack_eval_per_group": len(attack_eval) // 2,
        "attack_features": ["recon_error", "avg_confidence"],
        "attack_access": "conditional_model_outputs",
        "attack_threshold": 0.5,
        "bootstrap": reps,
        "interval": "95% stratified percentile, conditional on fitted attack and generator",
        "probability_draws": 1,
        "response_draws": 1,
        "seeds": dict(zip(["candidates", "query", "split", "bootstrap", "generation"], streams)),
        **metrics,
        "answer_match": utility.collision_rates(*sequences),
        "summary_match": utility.collision_rates(*map(utility.summaries, sequences)),
    }
    fit.write(Path(out) / "privacy.json", result)
    return result
