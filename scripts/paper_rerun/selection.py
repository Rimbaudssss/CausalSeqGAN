"""Covariate-dependent thinning of the outer training folds for the single-step RCT study."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

from scripts.revision import rct
from scripts.revision.rct_endpoints import RCT88
from scripts.revision.rct_scores import MODELS, analyse, write_csv

STRENGTH = 1.35
MIN_ARM = 8
SELECTION_SEEDS = {
    RCT88: 2026122501,
    "assistments_las2016": 2026122601,
    "assistments_abtest_study2": 2026122701,
}


def select(cells, x, seed):
    """Historical selection rule, given only training task, arm and standardised priors."""
    if list(cells) != ["task_key", "condition"] or len(x) != len(cells):
        raise ValueError("Selection requires task and arm labels aligned with training priors")
    if not np.isfinite(x).all() or not cells.condition.isin([0, 1]).all():
        raise ValueError("Invalid training covariates or arm")
    rng = np.random.default_rng(seed)
    beta = rng.normal(size=x.shape[1]).astype(np.float32)
    beta /= max(float(np.linalg.norm(beta)), 1e-6)
    retained = np.zeros(len(cells), dtype=bool)
    records = []
    for key, idx in cells.groupby("task_key", sort=False).indices.items():
        score = x[idx] @ beta
        score = (score - float(score.mean())) / max(float(score.std()), 1e-6)
        arm = cells.condition.iloc[idx].to_numpy(dtype=np.float32)
        logits = STRENGTH * (0.75 * score + 0.55 * (2 * arm - 1) * score - 0.15 * arm)
        probability = 0.18 + 0.72 / (1 + np.exp(-logits))
        keep = rng.random(len(idx)) < probability
        sampled = int(keep.sum())
        for level in (0, 1):
            group = np.flatnonzero(arm == level)
            if len(group) < MIN_ARM:
                raise ValueError(f"Insufficient training arm {level} in {key}")
            if keep[group].sum() < MIN_ARM:
                # Preserve all sampled rows and include the eight highest probabilities.
                keep[group[np.argsort(-probability[group])[:MIN_ARM]]] = True
        retained[idx] = keep
        records.append(
            dict(
                task_key=key,
                selection_seed=seed,
                n_before=len(idx),
                n_after=int(keep.sum()),
                restored=int(keep.sum()) - sampled,
                n0_after=int((arm[keep] == 0).sum()),
                n1_after=int((arm[keep] == 1).sum()),
                retention=float(keep.mean()),
            )
        )
    return retained, pd.DataFrame(records), beta


def thin_fold(rows, source, fold):
    train = rows.fold.ne(fold)
    priors = [c for c in rows if "_prior_" in c or c.startswith(("Prior ", "Prior."))]
    candidates = rows.loc[train, ["task_key", "condition", *priors]]
    x, columns, transform = rct.fit_feature_transform(
        candidates[priors], candidates[priors], clip=8
    )
    seed = SELECTION_SEEDS[source] + fold
    sample, stats, beta = select(candidates[["task_key", "condition"]], x, seed)
    keep = ~train.to_numpy()
    keep[train.to_numpy()] = sample
    selected = rows.loc[keep].reset_index(drop=True)
    fitting = selected[selected.fold.ne(fold)]
    holdout = selected[selected.fold.eq(fold)]
    if set(fitting.student_id) & set(holdout.student_id):
        raise ValueError("Student overlap after selection")
    if len(holdout) != int((~train).sum()) or not keep[~train.to_numpy()].all():
        raise ValueError("Incomplete holdout after selection")
    stats["train_participants_after"] = stats.task_key.map(
        fitting.groupby("task_key").student_id.nunique()
    )
    minimum = int(fitting.groupby(["task_key", "condition"]).student_id.nunique().min())
    if minimum < MIN_ARM:
        raise ValueError(f"Fewer than {MIN_ARM} distinct training students in an arm")
    profile = dict(
        selection_seed=seed,
        transform=transform,
        coefficients=dict(zip(columns, beta.tolist())),
        training_mask_sha256=hashlib.sha256(np.packbits(sample).tobytes()).hexdigest(),
        minimum_arm_students=minimum,
        participants_before=int(rows[train].student_id.nunique()),
        participants_after=int(fitting.student_id.nunique()),
        participants_eval=int(holdout.student_id.nunique()),
    )
    return selected, stats.assign(dataset=source, fold=fold), profile


def selected_audit(original, stats):
    audit = original.merge(stats, on=["dataset", "fold", "task_key"], validate="one_to_one")
    if len(audit) != len(original) or not audit.n_train.eq(audit.n_before).all():
        raise ValueError("Incomplete selection accounting")
    audit["n_total_before"] = audit.n_total
    audit["n_total"] = audit.n_after + audit.n_eval
    for name in ["n_train", "n0_train", "n1_train", "train_participants"]:
        audit[name + "_before"] = audit[name]
    audit["n_train"] = audit.n_after
    audit["n0_train"] = audit.n0_after
    audit["n1_train"] = audit.n1_after
    audit["train_participants"] = audit.train_participants_after
    if not (audit.n_train == audit.n0_train + audit.n1_train).all():
        raise ValueError("Inconsistent training arm totals")
    return audit


def retention_summary(stats):
    records = []
    for source, sub in [("overall", stats), *stats.groupby("dataset")]:
        for fold, part in [("all", sub), *sub.groupby("fold")]:
            before, after = int(part.n_before.sum()), int(part.n_after.sum())
            records.append(
                dict(
                    dataset=source,
                    fold=fold,
                    n_before=before,
                    n_after=after,
                    restored=int(part.restored.sum()),
                    retention=after / before,
                    mean_task_fold_retention=part.retention.mean(),
                    minimum_arm=int(part[["n0_after", "n1_after"]].min().min()),
                )
            )
    return pd.DataFrame(records)


def _run(out, smoke):
    config = rct.settings(smoke)
    sources, original, splits, files = rct.load_sources(config)
    tables, profiles, samples = [], {}, {}
    for source, (_, rows) in sources.items():
        for fold in range(config["folds"]):
            selected, stats, profile = thin_fold(rows, source, fold)
            samples[source, fold] = selected
            profiles[f"{source}_{fold}"] = profile
            tables.append(stats)
    stats = pd.concat(tables, ignore_index=True)
    audit = selected_audit(original, stats)
    summary = retention_summary(stats)
    code = [
        Path("scripts/paper_rerun/selection.py"),
        Path("configs/rct.json"),
        *Path("scripts/revision").glob("rct*.py"),
        *Path("src").rglob("*.py"),
    ]
    manifest = dict(
        study="training_selection",
        smoke=smoke,
        device="cpu",
        threads=2,
        strength=STRENGTH,
        min_arm=MIN_ARM,
        selection_seeds=SELECTION_SEEDS,
        endpoint="retained_training_cutoff",
        config=config,
        splits=splits,
        input_sha256=files,
        source_sha256={p.as_posix(): rct.digest(p) for p in code},
        selection=profiles,
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            scipy=scipy.__version__,
        ),
    )
    frozen = out / "selection_manifest.json"
    if frozen.is_file() and json.loads(frozen.read_text(encoding="utf-8")) != json.loads(
        json.dumps(manifest)
    ):
        raise ValueError("Selection inputs changed. Use an independent output directory.")
    if not frozen.is_file() and any((out / source).exists() for source in sources):
        raise ValueError("Refusing to reuse unverified model files")
    rct.save_json(frozen, manifest)
    write_csv(out / "selection_by_task.csv", stats)
    write_csv(out / "retention.csv", summary)
    write_csv(out / "split_audit.csv", audit)
    print(summary.to_string(index=False), flush=True)
    parts = []
    for (source, fold), rows in samples.items():
        parts.append(
            rct.fit_fold(
                out,
                source,
                sources[source][0],
                rows,
                audit,
                fold,
                config,
                torch.device("cpu"),
                source == RCT88,
            )
        )
    folds, observed = [pd.concat(items, ignore_index=True) for items in zip(*parts)]
    if len(observed) != int(original.n_eval.sum()) or len(folds) != len(audit) * len(MODELS) * len(
        config["seeds"]
    ):
        raise ValueError("Incomplete held-out RCT coverage")
    write_csv(out / "fold_predictions.csv", folds)
    analyse(folds, observed, out, config["seeds"], config["draws"])
    rct.save_json(
        out / "complete.json",
        dict(
            manifest=rct.digest(frozen),
            smoke=smoke,
            predictions=len(folds),
            retention=summary.iloc[0].retention,
        ),
    )


def run(out: Path, smoke=False):
    """Run the CPU selection sensitivity study in a separate output directory."""
    out = Path(out)
    if smoke:
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            _run(out, smoke)
    finally:
        torch.set_num_threads(previous)
