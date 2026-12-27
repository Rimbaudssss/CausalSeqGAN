"""Scheduled practice with discrete skill mastery and fatigue."""

import numpy as np

from scripts.revision.irt import BUDGET, budget_action, split

WORLDS = {
    "easy_first": (19001, 19002, 19003),
    "hard_first": (19101, 19102, 19103),
}
K = 20
LIMIT = 10


def layout(cfg, curriculum, seed):
    n = sum(cfg[k] for k in ("train", "validation", "test"))
    rng = np.random.default_rng([seed, 11])
    shape = (n, cfg["steps"])
    x = (2 * rng.beta(2, 2, (n, 5)) - 1).astype("f")
    skill = rng.integers(5, size=shape)
    t = np.arange(shape[1])
    hard = (t < 10) == (curriculum == "hard_first")
    clustered = rng.integers(4, size=shape) + 6 * hard
    use_block = (rng.random(shape) < 0.8) & (t < K)
    level = np.where(use_block, clustered, rng.integers(10, size=shape))
    return dict(X=x, A=skill * 10 + level, **split(n, cfg))


def path(x, items, rng, policy=None):
    n, steps = items.shape
    idx = np.arange(n)
    mastered = rng.random(x.shape) < 0.42 + 0.32 * x
    last = np.full(x.shape, -1, dtype=int)
    fatigue = np.zeros(n)
    streak = np.zeros(n, dtype=int)
    balance = np.full(n, LIMIT, dtype=int)
    t = np.empty_like(items)
    y = np.empty((n, steps), dtype="f")
    total = np.zeros(n)
    for j in range(steps):
        skill, level = np.divmod(items[:, j], 10)
        difficulty = level / 9
        # Reuse all four shocks across policy paths, regardless of the chosen actions.
        allocate, retain, answer, learn = rng.random((4, n))
        if policy is None:
            need = 0.35 * difficulty + 0.23 * (streak > 0) - 0.14 * x[idx, skill]
            hint = 0.23 + 0.18 * need
            example = 0.09 + 0.28 * need + 0.09 * (streak >= 2)
            # A tenth of assignments are uniform over the three arms.
            hint, example = 0.9 * hint + 0.1 / 3, 0.9 * example + 0.1 / 3
            a = (allocate < hint + example).astype(int) + (allocate < example)
        else:
            a = budget_action(policy, j, streak, balance)
            balance -= a
        gap = j - last[idx, skill]
        retention = np.power(0.969, np.maximum(0, gap - 1))
        known = mastered[idx, skill] & (retain < retention)
        p = np.where(known, 0.96 - 0.31 * difficulty, 0.53 - 0.46 * difficulty)
        recovery = np.choose(a, [0, 0.37, 0.67]) / (1 + 0.23 * fatigue)
        p += (1 - p) * recovery
        correct = answer < p
        acquisition = (np.choose(a, [0.07, 0.17, 0.34]) + 0.08 * correct) / (1 + 0.12 * fatigue)
        mastered[idx, skill] = known | (learn < acquisition)
        last[idx, skill] = j
        streak = (streak + 1) * ~correct
        fatigue = 0.7 * fatigue + a
        t[:, j], y[:, j] = a, correct
        total += p
    if policy is not None and np.any(balance < 0):
        raise ValueError("Oracle exceeded the assistance budget")
    return t, y, total / steps


def observed(cfg, curriculum, seed):
    data = layout(cfg, curriculum, seed)
    t, y, _ = path(data["X"], data["A"], np.random.default_rng([seed, 12]))
    test = data["test_idx"]
    t[test], y[test] = 0, 0
    data.update(T=t, Y=y, M=np.ones_like(y))
    indices = np.concatenate([data[f"{s}_idx"] for s in ("train", "val", "test")])
    if len(np.unique(data["learner_group"][indices])) != len(data["X"]):
        raise ValueError("Student split is not disjoint")
    if not np.array_equal(np.unique(t[data["train_idx"]]), np.arange(3)):
        raise ValueError("Incomplete assistance vocabulary")
    if not np.array_equal(np.unique(data["A"][data["train_idx"]]), np.arange(50)):
        raise ValueError("Incomplete item vocabulary")
    return data


def reference(cfg, curriculum, seed, draws=64):
    data = layout(cfg, curriculum, seed)
    ids = data["test_idx"]
    x, items = data["X"][ids], data["A"][ids, :K]
    values = np.zeros((len(ids), len(BUDGET)))
    costs = np.zeros_like(values)
    for first in range(0, draws, 8):
        count = min(draws - first, 8)
        profiles = np.tile(x, (count, 1))
        schedule = np.tile(items, (count, 1))
        for j in range(len(BUDGET)):
            rng = np.random.default_rng([seed, 13, first])
            t, _, value = path(profiles, schedule, rng, policy=j)
            values[:, j] += value.reshape(count, -1).sum(axis=0)
            costs[:, j] += t.sum(1).reshape(count, -1).sum(axis=0)
    return values / draws, costs / draws
