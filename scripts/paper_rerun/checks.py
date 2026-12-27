"""Independent checks using raw records, matched student IDs and saved predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.revision import fit, rct, run, simulation
from scripts.revision.irt import BUDGET
from scripts.revision.rct_scores import METRICS, MODEL_ORDER, MODELS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_parent(root):
    manifest = read(root / "manifest.json")
    require(manifest["source_sha256"] == run.sources(), "Parent sources changed")
    require(not manifest["config"].get("smoke"), "Cannot mix pilot and formal runs")
    return manifest["config"]


def verify(root, job):
    require(run.verify(root, root / "jobs" / (job + ".json")), f"Missing files or hashes for {job}")


def old_features():
    result = {}
    for name in ("assist09", "statics", "oulad"):
        with np.load(Path("data") / (name + ".npz")) as z:
            m, t, y, x = [z[key] for key in ("M", "T", "Y", "X")]
            n = m.sum(1).clip(min=1)
            item = dict(
                students=len(x),
                valid=int(m.sum()),
                exposed=int((m * t).sum()),
                correct_exposed=int((m * t * y).sum()),
            )
            for field, value in (
                ("all_outcomes", (m * y).sum(1) / n),
                ("all_actions", (m * t).sum(1) / n),
                ("length", n / m.shape[1]),
            ):
                err = np.max(np.abs(x - value[:, None]), axis=0)
                item[field + "_matching_columns"] = (np.flatnonzero(err < 1e-6) + 1).tolist()
            result[name] = item
    return result


def observations(root, out):
    verify(root, "observations")
    dest = root / "observations"
    records = []
    support = []
    for dataset in ("assist09", "statics", "oulad"):
        for prefix in ("", "_coverage"):
            name = dataset + prefix
            with np.load(dest / (name + ".npz")) as f:
                ix = [f[key + "_idx"] for key in ("train", "val", "test")]
                groups = [np.unique(f["learner_group"][v]) for v in ix]
                overlap = sum(
                    np.intersect1d(g, h).size for j, g in enumerate(groups) for h in groups[:j]
                )
                require(
                    not overlap
                    and np.array_equal(np.sort(np.concatenate(ix)), np.arange(len(f["X"]))),
                    name + " partition",
                )
                require((f["X"] == 1).all() and f["X"].shape[1] == 1, name + " static covariates")
                require((np.diff(f["M"].astype(int), axis=1) <= 0).all(), name + " mask")
                known = np.unique(f["A"][ix[0]])
                for k, v, g in zip(("train", "val", "test"), ix, groups):
                    require(
                        not np.setdiff1d(f["A"][v], np.r_[known, 0, 1]).size, name + " vocabulary"
                    )
                    records.append(
                        dict(
                            corpus=name,
                            split=k,
                            students=len(g),
                            episodes=len(v),
                            events=int(f["M"][v].sum()),
                            student_overlap=overlap,
                            constant_baseline=True,
                        )
                    )
        values = pd.read_csv(dest / (dataset + "_support.csv"), dtype={"clip": str})
        for (policy, clip), frame in values.groupby(["policy", "clip"]):
            f = frame.sort_values("h")
            ok = (
                f.n_match.ge(30)
                & f.n_match_students.ge(30)
                & f.ess.ge(30 - 1e-10)
                & f.student_ess.ge(30 - 1e-10)
                & f.ness.ge(0.01)
                & f.student_ness.ge(0.01)
            )
            h = int(np.logical_and.accumulate(ok.to_numpy()).sum()) - 1
            require(f.h_star.fillna(-1).eq(h).all(), dataset + " support horizon")
            terminal = f.iloc[-1]
            support.append(
                dict(
                    dataset=dataset,
                    policy=policy,
                    clip=clip,
                    h_star=h if h >= 0 else None,
                    last_logged_step=int(terminal.h),
                    terminal_n=terminal.n_match,
                    terminal_students=terminal.n_match_students,
                    terminal_ess=terminal.ess,
                    terminal_student_ess=terminal.student_ess,
                    max_raw=f.max_raw.max(),
                    max_clip_fraction=f.clip_fraction_matched.max(),
                    switch_supported=terminal.switch_supported,
                )
            )
    require(len(support) == 48, "Incomplete clipping grid")
    pd.DataFrame(records).to_csv(out / "student_partitions.csv", index=False)
    pd.DataFrame(support).to_csv(out / "support.csv", index=False)
    fit.write(out / "legacy_features.json", old_features())


def first_replication(root, out):
    name = "multi_0_711"
    verify(root, name)
    base = root / "datasets" / name
    with np.load(base / "oracle.npz") as z:
        truth = z["budget"].mean((0, 2), dtype="d")
    estimates = []
    for path in sorted(base.glob("models/*/*/policies.csv")):
        method = path.parent.parent.name
        if method == "diffusion":
            continue
        frame = pd.read_csv(path).query("kind=='budget'").set_index("policy").loc[list(BUDGET)]
        pred = frame.pred.to_numpy()
        np.testing.assert_allclose(frame.truth, truth, atol=1e-8)
        require(frame.pred_cost.le(10).all() and frame.true_cost.le(10).all(), "Budget exceeded")
        estimates.append((method, path.parent.name, pred))
    with np.load(base / "direct.npz") as z:
        for key in z.files:
            estimates.append((key, "fixed", z[key].mean(0)))
    rows = []
    for method, seed, values in estimates:
        j = values.argmax()
        rows.append(
            dict(
                method=method,
                seed=seed,
                choice=BUDGET[j],
                value_mae=np.abs(values - truth).mean(),
                regret=truth.max() - truth[j],
                optimal=bool(truth[j] == truth.max()),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "budget_711_by_seed.csv", index=False)
    df.groupby("method")[["value_mae", "regret", "optimal"]].mean().sort_values("regret").to_csv(
        out / "budget_711.csv"
    )


def probe_suffix(root, out):
    """Change only the suffix. Every prefix forecast must remain invariant."""
    base = root / "datasets" / "multi_0_711"
    from scripts.revision.irt import generate

    cfg = read(root / "manifest.json")["config"]
    data, _ = generate(cfg, 711, 3, 0)
    ids = data["val_idx"][:64]
    rows = []
    for name in cfg["methods"]:
        ckpt = Path(read(base / "models" / name / "42" / "complete.json")["checkpoint"])
        wrapper = fit.load(ckpt, torch.device("cpu"))
        for key in ("T", "A", "M"):
            changed = dict(data)
            v = data[key].copy()
            v[ids, 10:] = 0 if key == "M" else (v[ids, 10:] + 1) % (3 if key == "T" else 50)
            changed[key] = v

            def predict(table):
                return simulation.simulate(
                    wrapper, table, ids, torch.device("cpu"), 1, 23017, causal=True
                )[0][:, :10]

            diff = np.abs(predict(data) - predict(changed))
            rows.append(
                dict(
                    model=name,
                    changed=key,
                    max_change=diff.max(),
                    mean_change=diff.mean(),
                    over_tolerance=int((diff > 1e-6).sum()),
                )
            )
            require(name == "diffusion" or diff.max() < 1e-6, name + " uses future " + key)
    pd.DataFrame(rows).to_csv(out / "future_perturbation.csv", index=False)


def audit_rct(root, out, published_only=False):
    if not published_only:
        verify(root, "rct")
    sources, audit, _, _ = rct.load_sources(rct.settings(False))
    require(audit.participant_overlap.eq(0).all() and len(audit) == 354, "Incorrect RCT partition")
    reports = []
    for endpoint in ("published",) if published_only else ("published", "training_cutoff"):
        folder = root / "rct" / endpoint
        frame = pd.read_csv(folder / "fold_predictions.csv", float_precision="round_trip")
        keys = ["dataset", "task_key", "fold"]
        require(
            len(frame) == 354 * 3 * len(MODELS)
            and not frame.duplicated([*keys, "model", "seed"]).any(),
            "Bad fold grid",
        )
        groups = []
        for source, (_, rows) in sources.items():
            for fold in range(3):
                held = rows.fold.eq(fold)
                x = rows.loc[held].copy()
                val = x.y_binary.to_numpy(float)
                if endpoint == "training_cutoff" and source == rct.RCT88:
                    cut = rows[~held].groupby("task_key").normalized_student_learning.mean()
                    val = np.where(
                        x.dependent_measure.eq("completion"),
                        val,
                        (x.normalized_student_learning > x.task_key.map(cut)).astype(float),
                    )
                ref = x.assign(y=val).groupby(["task_key", "condition"]).y.mean().unstack()
                ref.columns = ["r0", "r1"]
                ref["n"] = x.groupby("task_key").size()
                groups.append(ref.reset_index().assign(dataset=source, fold=fold))
        checked = frame.merge(pd.concat(groups), on=keys, validate="many_to_one")
        require(
            len(checked) == len(frame) and checked.n.eq(checked.n_eval).all(),
            "Unmatched RCT reference",
        )
        gap = max((checked[f"fold_true_value_t{j}"] - checked[f"r{j}"]).abs().max() for j in (0, 1))
        require(gap < 1e-11, "Held-out reference discrepancy")
        v0, v1 = checked.model_value_t0, checked.model_value_t1
        contrast = v1 - v0 - (checked.r1 - checked.r0)
        picked = np.where(v1 >= v0, checked.r1, checked.r0)
        for key, value in zip(
            METRICS,
            [
                abs(contrast),
                contrast**2,
                abs(np.maximum(v1, v0) - picked),
                np.maximum(checked.r0, checked.r1) - picked,
            ],
        ):
            checked[key] = value * checked.n / checked.n_total
        unit = ["model", "seed", "dataset", "experiment_id"]
        tasks = checked.groupby([*unit, "task_key"])[METRICS].sum()
        scores = tasks.groupby(unit).mean().groupby(unit[:-1]).mean()
        scores["ate_rmse"] = np.sqrt(scores["ate_rmse"])
        overall = scores.groupby(["model", "seed"]).mean()
        reported = (
            pd.read_csv(folder / "seed_metrics.csv")
            .query("scope=='overall'")
            .set_index(["model", "seed"])
        )
        error = (overall - reported.loc[overall.index, METRICS]).abs().max().max()
        require(len(overall) == 45 and error < 1e-11, "Independent score mismatch")
        reports.append(
            dict(
                endpoint=endpoint,
                fold_cells=len(audit),
                predictions=len(checked),
                max_target_error=gap,
                max_metric_error=error,
                max_overlap=int(audit.participant_overlap.max()),
            )
        )
        metrics = pd.read_csv(folder / "metrics.csv")
        fam = metrics[(metrics.scope == "family") & metrics.model.isin(MODEL_ORDER[1:])]
        winner = fam.loc[fam.groupby(["group", "metric"])["mean"].idxmin()]
        require(len(winner) == 24, "Missing intervention family")
        winner.to_csv(out / (endpoint + "_family_comparators.csv"), index=False)
    pd.DataFrame(reports).to_csv(out / "references.csv", index=False)
