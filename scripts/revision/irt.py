"""Paired dynamic IRT worlds. Arrays with simulated targets are held out of fitting."""

import numpy as np
from scipy.special import expit

FIXED = ("never", "always", "early_on", "late_on")
BUDGET = ("early", "late", "hint_after_error", "escalate")


def budget_action(policy, t, errors, left):
    if policy < 2:
        requested = int((t < 10) == (policy == 0))
    elif policy == 2:
        requested = errors > 0
    elif policy == 3:
        requested = np.minimum(errors, 2)
    else:
        raise ValueError(policy)
    return np.minimum(requested, left).astype(np.int64)


def split(n, cfg):
    idx = np.random.default_rng(cfg["split_seed"]).permutation(n)
    train, val, test = np.split(idx, [cfg["train"], cfg["train"] + cfg["validation"]])
    assert len(test) == cfg["test"]
    return dict(train_idx=train, val_idx=val, test_idx=test, learner_group=np.arange(n))


def generate(cfg, seed, actions, strength, visible=False):
    n = cfg["train"] + cfg["validation"] + cfg["test"]
    length = cfg["steps"]
    ids = split(n, cfg)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 5)).astype("f")
    item = rng.standard_normal((50, 5)).astype("f")
    item /= np.linalg.norm(item, axis=1, keepdims=True)
    a = rng.integers(50, size=(n, length))
    u = rng.standard_normal(n).astype("f")
    noise = rng.normal(0, 0.05, size=(n, length, 5)).astype("f")
    uy, ut = rng.random((2, n, length), dtype=np.float32)
    immediate = np.array([0, 0.75, 1.20], dtype="f")
    gain = np.array([0, 0.25, 0.40], dtype="f")

    def path(idx, forced=None, policy=None):
        horizon = cfg["budget_window"] if policy is not None else length
        theta = x[idx].copy()
        t = np.zeros((len(idx), horizon), dtype=np.int64)
        y = np.zeros(t.shape, dtype="f")
        p = np.empty_like(y)
        errors = np.zeros(len(idx), dtype=int)
        remaining = np.full(len(idx), cfg["action_budget"])
        for j in range(horizon):
            v = item[a[idx, j]]
            baseline = (x[idx] * v).sum(1)
            if forced is not None:
                act = forced[:, j]
            elif policy is not None:
                act = budget_action(policy, j, errors, remaining)
                remaining -= act
            else:
                need = -0.45 * baseline + 0.60 * (errors > 0) - strength * u[idx]
                # Ordered allocation, with proportional odds and no hidden history at zero.
                act = (ut[idx, j] < expit(need - 0.25)).astype(int)
                if actions == 3:
                    act += ut[idx, j] < expit(need - 1.35)
            t[:, j] = act
            response = 1 - 0.25 * np.tanh(baseline)
            p[:, j] = expit((theta * v).sum(1) + 0.65 * u[idx] + immediate[act] * response)
            y[:, j] = uy[idx, j] < p[:, j]
            theta += (0.10 * (y[:, j] - p[:, j]) + gain[act] * response)[:, None] * v + noise[
                idx, j
            ]
            errors = (errors + 1) * (y[:, j] == 0)
        return t, y, p

    t, y, _ = path(np.arange(n))
    idx = ids["test_idx"]
    # Expected rewards conditional on the realised past reduce final Bernoulli noise.
    cf = np.zeros((len(idx), len(cfg["t0"]), actions, length), dtype="f")
    for j, start in enumerate(cfg["t0"]):
        for arm in range(actions):
            forced = t[idx].copy()
            forced[:, start] = arm
            _, _, pr = path(idx, forced)
            cf[:, j, arm, : length - start] = pr[:, start:]
    fixed = []
    for seq in fixed_paths(length):
        fixed.append(path(idx, np.broadcast_to(seq, (len(idx), length)))[2])
    truth = dict(pulse=cf, fixed=np.stack(fixed, 1), u=u)
    if actions == 3:
        simulations = [path(idx, policy=i) for i in range(4)]
        truth["budget"] = np.stack([s[2] for s in simulations], 1)
        truth["cost"] = np.stack([s[0].sum(1) for s in simulations], 1)
        assert np.all(truth["cost"] <= cfg["action_budget"])
    return dict(
        X=np.column_stack([x, u]) if visible else x, A=a, T=t, Y=y, M=np.ones_like(y), **ids
    ), truth


def fixed_paths(length):
    j = np.arange(length)
    return np.array([j < 0, j >= 0, j < 10, j >= 10], dtype=np.int64)
