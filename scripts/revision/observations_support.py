"""Held-out prefix diagnostics for observed help-seeking and resource use."""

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

from scripts.revision.observations import sha256


def past(x: np.ndarray) -> np.ndarray:
    return np.pad(x[:, :-1], ((0, 0), (1, 0)))


def design(data, idx):
    """Baseline context plus actions and observed outcomes through the previous event."""
    row, t = np.nonzero(data["M"][idx])
    a = data["T"][idx]
    observed = data["observed"][idx]
    prior = past(np.isfinite(observed).astype(int))
    y = past(np.nan_to_num(observed))
    stats = np.column_stack(
        [
            past(a)[row, t],
            past(a).cumsum(axis=1)[row, t] / np.maximum(t, 1),
            prior[row, t],
            y[row, t],
            y.cumsum(axis=1)[row, t] / np.maximum(prior.cumsum(axis=1)[row, t], 1),
        ]
    )
    return np.column_stack([data["A"][idx][row, t], t]), stats, a[row, t]


def propensity(data):
    code, x, y = design(data, data["train_idx"])
    test = data["test_idx"]
    code_eval, x_eval, _ = design(data, test)
    enc = OneHotEncoder(handle_unknown="ignore")
    features = hstack((enc.fit_transform(code), x), format="csr")
    eval_features = hstack((enc.transform(code_eval), x_eval), format="csr")
    if len(np.unique(y)) < 2:
        raise ValueError("Both exposures required in training")
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(max_iter=1000, tol=1e-7).fit(features, y)
        p = np.full(data["M"][test].shape, 0.5)
        p[data["M"][test].astype(bool)] = model.predict_proba(eval_features)[:, 1]
    return p


def schedules(length):
    t = np.arange(length)
    return {
        "never": np.zeros(length, int),
        "always": np.ones(length, int),
        "early_on": (t < max(1, round(length * 0.2))).astype(int),
        "late_on": (t >= max(1, round(length * 0.8))).astype(int),
    }


def ess(w):
    # The scale change here occurs after truncation and cancels in the ratio.
    w = w / w.max() if w.size else w
    return float(w.sum() ** 2 / (w @ w)) if w.size else 0.0


def support_rows(a, mask, groups, p, policy, path, clip):
    """Weights are cumulative, unnormalised inverse probabilities of a matching prefix."""
    if np.any(np.diff(mask.astype(int), axis=1) > 0) or not np.isfinite(p).all():
        raise ValueError("Invalid padding or non-finite propensity")
    guarded = np.clip(p, 1e-6, 1 - 1e-6)
    observed_p = np.where(a == 1, guarded, 1.0 - guarded)
    log_w = np.cumsum(-np.log(observed_p), axis=1)
    matches = np.logical_and.accumulate((a == path) & mask.astype(bool), axis=1)
    horizon = episode_horizon = -1
    rows = []
    for h in range(a.shape[1]):
        valid = mask[:, h].astype(bool)
        at_risk = valid.sum()
        if not at_risk:
            break
        matched = matches[:, h]
        raw = np.exp(log_w[matched, h])
        weights = np.minimum(raw, clip)
        n_students = len(np.unique(groups[valid]))
        _, ix = np.unique(groups[matched], return_inverse=True)
        cluster_w = np.bincount(ix, weights=weights)
        episode_ess, student_ess = ess(weights), ess(cluster_w)
        episode_pass = (
            len(raw) >= 30 and episode_ess >= 30 - 1e-10 and episode_ess / at_risk >= 0.01
        )
        student_pass = (
            len(cluster_w) >= 30 and student_ess >= 30 - 1e-10 and student_ess / n_students >= 0.01
        )
        if episode_pass and episode_horizon == h - 1:
            episode_horizon = h
        if episode_pass and student_pass and horizon == h - 1:
            horizon = h
        rows.append(
            {
                "policy": policy,
                "clip": "none" if np.isinf(clip) else str(clip),
                "h": h,
                "action": path[h],
                "n_at_risk": at_risk,
                "n_students": n_students,
                "n_match": len(raw),
                "n_match_students": len(cluster_w),
                "ess": episode_ess,
                "ness": episode_ess / at_risk,
                "student_ess": student_ess,
                "student_ness": student_ess / n_students,
                "max_raw": raw.max(initial=0.0),
                "max_weight": weights.max(initial=0.0),
                "clip_fraction_matched": float((raw > clip).mean()) if len(raw) else None,
                "clip_fraction_all": (raw > clip).sum() / at_risk,
                "episode_pass": episode_pass,
                "student_pass": student_pass,
                "supported": h == horizon,
            }
        )
    switch = np.flatnonzero(np.diff(path)) + 1
    for row in rows:
        row["episode_h_star"] = episode_horizon if episode_horizon >= 0 else None
        row["h_star"] = horizon if horizon >= 0 else None
        row["switch"] = switch[0] if len(switch) else None
        row["switch_supported"] = horizon >= switch[0] if len(switch) else None
    return rows


def evaluate_support(name: str, out: Path):
    path = out / (name + "_coverage.npz")
    metadata = json.loads((out / (name + ".json")).read_text(encoding="utf-8"))
    if sha256(path) != metadata["coverage"]["sha256"]:
        raise ValueError("Coverage archive does not match the preparation manifest")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    test = data["test_idx"]
    p = propensity(data)
    a, mask, groups = (data[key][test] for key in ["T", "M", "learner_group"])
    steps = []
    for h in range(a.shape[1]):
        valid = mask[:, h].astype(bool)
        if not valid.any():
            break
        prob = p[valid, h]
        action = a[valid, h]
        steps.append(
            {
                "dataset": name,
                "h": h,
                "n_at_risk": len(action),
                "students": len(np.unique(groups[valid])),
                "action_0": int((action == 0).sum()),
                "action_1": int(action.sum()),
                "observed_rate": action.mean(),
                "predicted_rate": prob.mean(),
                "min_p": prob.min(),
                "max_p": prob.max(),
                "brier": np.mean((prob - action) ** 2),
                "p_guard_count": int(((prob < 1e-6) | (prob > 1 - 1e-6)).sum()),
            }
        )
    details = []
    for policy, schedule in schedules(a.shape[1]).items():
        for clip in [np.inf, 5, 10, 20]:
            details.extend(support_rows(a, mask, groups, p, policy, schedule, clip))
    rows = pd.DataFrame(details)
    rows.insert(0, "dataset", name)
    summary = rows.loc[
        rows.h == 0,
        ["dataset", "policy", "clip", "episode_h_star", "h_star", "switch", "switch_supported"],
    ]
    rows.to_csv(out / (name + "_support.csv"), index=False)
    summary.to_csv(out / (name + "_horizons.csv"), index=False)
    pd.DataFrame(steps).to_csv(out / (name + "_exposure.csv"), index=False)
    print(summary.loc[summary["clip"] == "10"].to_string(index=False), flush=True)
