"""RCT endpoint construction and decision checks in the original log units."""

from __future__ import annotations

import hashlib
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

RCT88 = "assistments_rct88"
RAW_UNITS = {
    "posttest": "posttest proportion correct",
    "problem set correctness": "condition proportion correct",
    "problems to mastery": "negative number of condition problems",
    "completion": "assignment completion indicator",
}


def training_threshold(rows, training):
    """Return task thresholds and labels without fitting a cutoff on evaluation rows."""
    mean = training.groupby("task_key").normalized_student_learning.mean()
    threshold = rows.task_key.map(mean)
    if threshold.isna().any():
        raise ValueError("Missing training endpoint mean")
    completion = rows.dependent_measure.eq("completion")
    labels = rows.normalized_student_learning.gt(threshold).astype(float)
    return threshold.mask(completion), labels.where(~completion, rows.y_binary)


def assignment_log(experiment: str, root: Path | None):
    name = f"{experiment}/exp_alogs.csv"
    if root is not None:
        content = (root / name).read_bytes()
    else:
        path = f"d14a807:DataSet/assistments_rct88/env/data/{name}"
        content = subprocess.check_output(["git", "show", path])
    data = pd.read_csv(io.BytesIO(content), dtype={"student_id": str})
    return data, hashlib.sha256(content).hexdigest()


def original_measure(log, endpoint):
    """Use only unambiguous per-participant records. Higher scores are preferable."""
    log = log[~log.student_id.duplicated(keep=False)].set_index("student_id")
    if endpoint == "problems to mastery":
        count = log.condition_problem_count
        return -count.where(count.gt(0))
    if endpoint == "posttest":
        total, correct = log.posttest_problem_count, log.posttest_correct
    elif endpoint == "problem set correctness":
        total, correct = log.condition_problem_count, log.condition_total_correct
    else:
        raise ValueError(endpoint)
    ratio = correct / total.where(total.gt(0))
    return ratio.where(ratio.between(0, 1))


def raw_references(rows, root):
    """Raw-scale arm references are isolated from all fitting and prediction code."""
    records, digests = [], {}
    for (experiment, endpoint), group in rows.groupby(["experiment_id", "dependent_measure"]):
        if endpoint == "completion":
            outcome = group.y_binary
        else:
            log, digests[experiment] = assignment_log(experiment, root)
            outcome = group.student_id.astype(str).map(original_measure(log, endpoint))
        for (key, fold), part in group.groupby(["task_key", "fold"]):
            record = dict(dataset=RCT88, task_key=key, fold=fold, unit=RAW_UNITS[endpoint])
            for arm, subset in part.groupby("condition"):
                y = outcome.loc[subset.index]
                record[f"raw_n{arm}"] = y.count()
                record[f"raw_coverage{arm}"] = y.notna().mean()
                record[f"raw_mu{arm}"] = y.mean()
                if endpoint != "problems to mastery":
                    record[f"raw_low{arm}"] = y.sum() / len(y)
                    record[f"raw_high{arm}"] = (y.sum() + y.isna().sum()) / len(y)
            records.append(record)
    return pd.DataFrame(records), digests


def raw_decisions(folds, references):
    data = folds[folds.dataset.eq(RCT88)].merge(
        references, on=["dataset", "task_key", "fold"], validate="many_to_one", how="left"
    )
    if data.unit.isna().any():
        raise ValueError("Missing raw endpoint audit")
    chosen = data.model_value_t1 >= data.model_value_t0
    data["selected_arm"] = chosen.astype(int)
    data["raw_selected"] = np.where(chosen, data.raw_mu1, data.raw_mu0)
    data["raw_ate"] = data.raw_mu1 - data.raw_mu0
    data["raw_regret"] = np.maximum(data.raw_mu1, data.raw_mu0) - data.raw_selected
    data["raw_ate_low"] = data.raw_low1 - data.raw_high0
    data["raw_ate_high"] = data.raw_high1 - data.raw_low0
    data["raw_regret_low"] = np.maximum(0, np.where(chosen, -data.raw_ate_high, data.raw_ate_low))
    data["raw_regret_high"] = np.maximum(0, np.where(chosen, -data.raw_ate_low, data.raw_ate_high))
    metrics = [
        "raw_coverage0",
        "raw_coverage1",
        "raw_selected",
        "raw_ate",
        "raw_regret",
        "raw_ate_low",
        "raw_ate_high",
        "raw_regret_low",
        "raw_regret_high",
    ]
    keys = ["unit", "label", "seed", "experiment_id", "task_key"]
    weight = data.n_eval / data.groupby(keys).n_eval.transform("sum")
    weighted = data[keys].copy()
    weighted[metrics] = data[metrics].mul(weight, axis=0)
    tasks = weighted.groupby(keys)[metrics].sum(min_count=3)
    experiments = tasks.groupby(level=keys[:-1]).mean()
    summary = experiments.groupby(level=keys[:3]).mean().reset_index()
    return data, summary
