"""Equal-cohort point estimates and paired student resampling."""

import numpy as np
import pandas as pd

from scripts.revision.irt import BUDGET

PRIMARY = "budget_regret"
SECONDARY = "budget_value_mae"
MODEL = "scm_causal"
METRICS = (PRIMARY, SECONDARY)


def scores(predicted, oracle):
    choice = predicted.argmax(axis=-1)
    value = np.take_along_axis(oracle, choice[..., None], axis=-1).squeeze(-1)
    regret = oracle.max(axis=-1) - value
    error = np.abs(predicted - oracle).mean(axis=-1)
    return np.stack((regret, error), axis=-1)


def cohort_rows(world, curriculum, truth, oracle_cost, forecasts, reps, seed):
    n, arms = truth.shape
    if arms != len(BUDGET) or truth.min() < 0 or truth.max() > 1:
        raise ValueError("Invalid oracle")
    index = list(forecasts)
    fit_values = [forecasts[key][0] for key in index]
    matrix = np.concatenate([truth] + fit_values, axis=1)
    rng = np.random.default_rng([seed, 17])
    boot = np.empty((reps + 1, len(index) + 1, arms))
    boot[0] = matrix.mean(0).reshape(-1, arms)
    for first in range(0, reps, 128):
        counts = rng.multinomial(n, np.full(n, 1 / n), size=min(reps - first, 128))
        batch = (counts / n) @ matrix
        boot[1 + first : 1 + first + len(batch)] = batch.reshape(len(batch), -1, arms)
    estimates = scores(boot[:, 1:], np.broadcast_to(boot[:, :1], boot[:, 1:].shape))
    averaged, aggregate, rows, policies = {}, [], [], []
    methods = sorted(set(m for m, s in index))
    for method in methods:
        group = [i for i, (m, s) in enumerate(index) if method == m]
        averaged[method] = estimates[:, group].mean(axis=1)
        for k, metric in enumerate(METRICS):
            aggregate.append(
                dict(
                    world=world,
                    curriculum=curriculum,
                    method=method,
                    metric=metric,
                    mean=averaged[method][0, k],
                    fit_sd=estimates[0, group, k].std(ddof=1) if len(group) > 1 else np.nan,
                )
            )
    ref = boot[0, 0]
    optimal = int(ref.argmax())
    for j, (method, fit_seed) in enumerate(index):
        pred = boot[0, j + 1]
        selected = int(pred.argmax())
        info = dict(world=world, curriculum=curriculum, method=method, seed=fit_seed)
        rows.append(
            dict(
                **info,
                optimal=BUDGET[optimal],
                chosen=BUDGET[selected],
                correct=int(selected == optimal),
                budget_regret=estimates[0, j, 0],
                budget_value_mae=estimates[0, j, 1],
            )
        )
        costs = forecasts[method, fit_seed][1]
        for p, label in enumerate(BUDGET):
            policies.append(
                dict(
                    **info,
                    policy=label,
                    oracle=ref[p],
                    predicted=pred[p],
                    true_cost=oracle_cost[:, p].mean(),
                    predicted_cost=costs[:, p].mean() if costs is not None else np.nan,
                )
            )
    return averaged, aggregate, rows, policies


def interval(values):
    lower, upper = np.quantile(values[1:], [0.025, 0.975])
    return dict(lower=lower, upper=upper)


def tables(cohorts):
    worlds = pd.DataFrame([r for c in cohorts for r in cohorts[c][1]])
    seeds = pd.DataFrame([r for c in cohorts for r in cohorts[c][2]])
    policies = pd.DataFrame([r for c in cohorts for r in cohorts[c][3]])
    methods = sorted(worlds.method.unique())
    rows, paired = [], []
    for scope in ["overall"] + sorted(worlds.curriculum.unique()):
        block = worlds if scope == "overall" else worlds[worlds.curriculum == scope]
        means = {
            m: np.mean([cohorts[c][0][m] for c in block.world.unique()], axis=0) for m in methods
        }
        for method, draws in means.items():
            for k, metric in enumerate(METRICS):
                sub = block[(block.method == method) & (block.metric == metric)]
                values = draws[:, k]
                np.testing.assert_allclose(values[0], sub["mean"].mean(), rtol=0, atol=1e-12)
                rows.append(
                    dict(
                        scope=scope,
                        method=method,
                        metric=metric,
                        mean=values[0],
                        world_sd=sub["mean"].std(ddof=1),
                        fit_sd_rms=np.sqrt((sub.fit_sd**2).mean()),
                        rank=1 + sum(a[0, k] < values[0] for a in means.values()),
                        **interval(values),
                    )
                )
                if method != MODEL:
                    diff = means[MODEL][:, k] - values
                    paired.append(
                        dict(
                            scope=scope,
                            metric=metric,
                            comparator=method,
                            delta=diff[0],
                            **interval(diff),
                        )
                    )
    return {
        "summary": pd.DataFrame(rows),
        "paired": pd.DataFrame(paired),
        "worlds": worlds,
        "seeds": seeds,
        "policies": policies,
    }
