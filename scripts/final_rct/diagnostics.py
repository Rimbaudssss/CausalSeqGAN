"""Cross-fitted residual adjustment and a matched non-neural diagnostic."""

import json

import numpy as np
import pandas as pd
from scipy.special import softmax

from scripts.revision import rct

from .train import BASE, DIAG, DIRECT, SEEDS, check, directory, endpoint, family, status

VAR = np.square([0, 0.02, 0.05, 0.10, 0.20, 0.40])


def moments(rows, fitfold, source, scores):
    tables = []
    for outer in sorted(set(range(3)) - {fitfold}):
        val_fold = 3 - outer - fitfold
        learning = rows[rows.fold.ne(outer)]
        valid = learning[learning.fold.eq(val_fold)]
        target = rows.loc[rows.fold.eq(outer), ["task_key"]]
        y = endpoint(valid, learning, source)
        assert set(valid.student_id).isdisjoint(rows.loc[rows.fold.eq(outer), "student_id"])
        for model, gs in [("csg_crossfit", scores), ("no_neural", scores * 0)]:
            g = gs.loc[valid.index]
            r = valid[["task_key", "condition"]].assign(y=y, g=g, residual=y - g)
            arms = (
                r.groupby(["task_key", "condition"]).residual.agg(["mean", "var", "size"]).unstack()
            )
            t = r.groupby("task_key").agg(
                y=("y", "mean"), g=("g", "mean"), n=("y", "size"), treated=("condition", "sum")
            )
            t["d"] = arms["mean"][1] - arms["mean"][0]
            floor = 1 / (4 * (arms["size"] + 1))
            t["v"] = (np.maximum(arms["var"], floor) / arms["size"]).sum(axis=1)
            t["target_g"] = target.assign(g=gs.loc[target.index]).groupby("task_key").g.mean()
            t["g_spread"] = r.groupby("task_key").g.std()
            assert np.isfinite(t.values).all() and t.v.gt(0).all()
            tables.append(
                t.assign(model=model, outer=outer, inner=val_fold, fit=fitfold).reset_index()
            )
    return pd.concat(tables, ignore_index=True)


def em(d, v, exp, prior):
    expw = 1 / exp.map(exp.value_counts()).to_numpy()
    den = v[:, None] + VAR[None, :]
    likelihood = -0.5 * (np.log(den) + d[:, None] ** 2 / den)
    pi = prior / prior.sum()
    for _ in range(64):
        r = softmax(likelihood + np.log(pi), axis=1)
        pi = prior + expw @ r
        pi /= pi.sum()
    post = softmax(likelihood + np.log(pi), axis=1)
    weight = (post * (VAR[None, :] / den)).sum(1)
    return pi, weight


def estimate(sub):
    w = sub.n / sub.groupby("task_key").n.transform("sum")
    weighted = pd.DataFrame(
        dict(
            d=sub.d * w,
            v=sub.v * w**2,
            mean_y=sub.y * w,
            shift=(sub.target_g - sub.g) * w,
            sd_g=sub.g_spread * w,
            n=sub.n,
            treated=sub.treated,
        )
    )
    t = weighted.groupby(sub.task_key).sum().reset_index()
    t[["experiment_id", "pair", "endpoint"]] = t.task_key.str.split("||", regex=False, expand=True)
    t["family"] = t.pair.map(family)
    p, _ = em(t.d.to_numpy(), t.v.to_numpy(), t.experiment_id, np.ones(len(VAR)))
    for fam, f in t.groupby("family"):
        _, w = em(f.d.to_numpy(), f.v.to_numpy(), f.experiment_id, 12 * p)
        t.loc[f.index, "shrinkage_multiplier"] = w
    delta = (t.shrinkage_multiplier * t.d).clip(-1, 1)
    alpha = t.treated / t.n
    lower = np.maximum(alpha * delta, -(1 - alpha) * delta)
    upper = np.minimum(1 + alpha * delta, 1 - (1 - alpha) * delta)
    center = (t.mean_y + t["shift"]).clip(lower=lower, upper=upper)
    t["p0"] = (center - alpha * delta).clip(0, 1)
    t["p1"] = (center + (1 - alpha) * delta).clip(0, 1)
    np.testing.assert_allclose(t.p1 - t.p0, delta, atol=1e-12, rtol=0)
    assert t.p0.between(0, 1).all() and t.p1.between(0, 1).all()
    return t


def identity(t):
    t[["experiment_id", "pair", "endpoint"]] = t.task_key.str.split("||", regex=False, expand=True)
    t["family"] = t.pair.map(family)
    return t


def seal(data):
    status("sealing", completed=54, total=54)
    records = []
    manifest = rct.digest(BASE / "training_manifest.json")
    for seed in SEEDS:
        for source in sorted(data):
            for outer in range(3):
                path = directory(True, seed, source, outer)
                check(path, manifest)
                direct = identity(pd.read_csv(path / "arms.csv", float_precision="round_trip"))
                records.append(direct.assign(model=DIRECT, seed=seed, dataset=source, fold=outer))
                tables = []
                for fit in sorted({0, 1, 2} - {outer}):
                    inner = directory(False, seed, source, fit)
                    check(inner, manifest)
                    part = pd.read_csv(inner / "moments.csv", float_precision="round_trip")
                    part = part[part.outer.eq(outer)]
                    assert part.fit.eq(fit).all() and part.inner.eq(3 - outer - fit).all()
                    tables.append(part)
                m = pd.concat(tables, ignore_index=True)
                assert not m.duplicated(["model", "task_key", "inner"]).any()
                assert m.groupby(["model", "task_key"]).size().eq(2).all()
                for tag in DIAG:
                    raw = m.loc[m.model.eq(tag)]
                    result = estimate(raw)
                    changed = estimate(raw.assign(target_g=1 - raw.target_g))
                    np.testing.assert_allclose(
                        result.p1 - result.p0, changed.p1 - changed.p0, atol=1e-12, rtol=0
                    )
                    records.append(result.assign(model=tag, dataset=source, seed=seed, fold=outer))
    all_arms = pd.concat(records, ignore_index=True)
    assert (
        len(all_arms) == 118 * 3 * 3 * 3
        and not all_arms.duplicated(["task_key", "dataset", "seed", "model", "fold"]).any()
    )
    assert all_arms.loc[all_arms.model.eq("no_neural"), "sd_g"].eq(0).all()
    assert all_arms.loc[all_arms.model.eq("csg_crossfit"), "sd_g"].gt(0).all()
    output = BASE / "sealed_arms.csv"
    stamp = BASE / "predictions_frozen.json"
    if stamp.exists():
        old = json.loads(stamp.read_text())
        assert old == dict(manifest=manifest, sha256=rct.digest(output), rows=len(all_arms))
        assert output.read_bytes() == all_arms.to_csv(index=False).encode()
    else:
        rct.write_csv(output, all_arms)
        rct.save_json(stamp, dict(manifest=manifest, sha256=rct.digest(output), rows=len(all_arms)))
