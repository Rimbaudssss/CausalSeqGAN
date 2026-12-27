"""Reconstruct randomized posttest panels and an opened-day vocabulary study panel."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_rct import DATASET_DIRS, build_tasks, load_benchmark_data

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs/revision.json").read_text(encoding="utf-8"))
REV = "d14a807:DataSet/assistments_rct88/env/data/"
OSF = "https://osf.io/download/bfcxv/"
FIELDS = [
    "user",
    "studyDay",
    "phase",
    "plan",
    "app_prompt_use",
    "learning_event",
    "lead.learning_event",
]
PRIORS = [
    "student_prior_" + c
    for c in (
        "average_correctness",
        "completed_problem_count",
        "median_time_on_task",
        "average_attempt_count",
        "median_first_response_time",
    )
]
PAIRS = [
    ("Non-Adaptive", "Adaptive"),
    ("Non-Motivational", "Motivational"),
    ("No Choice", "Choice"),
    ("No Emotion", "Emotion"),
    ("Multiple Choice", "Fill-In"),
    ("2 PTM", "3 PTM"),
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass
class Panel:
    name: str
    subject: np.ndarray
    arm: np.ndarray
    x: np.ndarray
    y: np.ndarray
    observed: np.ndarray
    design: np.ndarray
    reached: np.ndarray
    scored: np.ndarray

    @property
    def folds(self):
        def fold(s):
            digest = hashlib.sha256(f"{CONFIG['split_seed']}/{s}".encode()).digest()
            return int.from_bytes(digest[:8], "big") % 3

        return np.array([fold(s) for s in self.subject])

    def signature(self):
        digest = hashlib.sha256()
        for array in (
            self.subject,
            self.arm,
            self.x,
            self.y,
            self.observed,
            self.design,
            self.reached,
            self.scored,
            self.folds,
        ):
            values = np.ascontiguousarray(array, dtype="<f8")
            digest.update(str(values.shape).encode())
            digest.update(values.tobytes())
        return dict(
            panel=self.name,
            rows=len(self.y),
            length=self.y.shape[1],
            students=len(np.unique(self.subject)),
            sha256=digest.hexdigest(),
        )

    def validate(self):
        require(
            len(self.x) == len(self.subject) == len(self.arm) == len(self.y), "Inconsistent panel"
        )
        require(np.isin(self.y, [0, 1]).all() and np.isin(self.arm, [0, 1]).all(), "Nonbinary data")
        for a in (self.observed, self.design, self.reached, self.scored):
            require(a.shape == self.y.shape and a.dtype == bool, "Invalid panel mask")
        require(
            np.all(self.scored <= self.reached) and np.all(self.reached <= self.design),
            "Invalid reach",
        )
        require(
            np.all(self.y <= self.scored) and np.all(self.observed <= self.design), "Invalid score"
        )
        require(
            self.observed[:, 0].all() and np.all(self.observed[:, 1:] <= self.observed[:, :-1]),
            "Calendar gaps",
        )
        for fold in range(3):
            for z in (0, 1):
                require(
                    self.observed[(self.folds == fold) & (self.arm == z)].any(0).all(),
                    f"{self.name} lacks fold support",
                )


def _read(name, cols=None):
    local = os.getenv("ASSISTMENTS_RCT88_LOGS")
    path = (
        Path(local) / (name + ".csv")
        if local
        else io.BytesIO(subprocess.check_output(["git", "show", REV + name + ".csv"], cwd=ROOT))
    )
    return pd.read_csv(path, usecols=cols, low_memory=False)


def _assign(exp):
    a = _read(
        exp + "/exp_alogs",
        [
            "student_id",
            "assigned_condition",
            "posttest_problem_count",
            "posttest_correct",
            "start_time",
            "end_time",
        ],
    )
    a["raw"] = a.assigned_condition.str.lower().str.replace(r"\s+", "", regex=True)
    keep = a.raw.notna() & ~a.raw.isin(["unknown", "notassigned"]) & a.student_id.notna()
    known = a[keep].drop_duplicates(["student_id", "raw"])
    conflict = known.student_id.duplicated(keep=False)
    pop = known[~conflict].set_index("student_id").sort_index()
    return pop, dict(
        experiment=exp,
        records=len(a),
        unassigned=int((~keep).sum()),
        conflicting_ids=known[conflict].student_id.nunique(),
        assigned=len(pop),
        raw_arms=pop.raw.nunique(),
    )


def _posttest(exp, a):
    p = _read(
        exp + "/exp_plogs",
        [
            "student_id",
            "problem_id",
            "problem_part",
            "problem_condition",
            "scaffold_id",
            "start_time",
            "correct",
            "attempt_count",
            "first_answer",
        ],
    )
    p = p.loc[
        p.problem_condition.eq("Posttest") & p.scaffold_id.isna() & p.student_id.isin(a.index)
    ].copy()
    p["raw"] = p.student_id.map(a.raw)
    p["time"] = pd.to_datetime(p.start_time, format="mixed", utc=True, errors="coerce")
    p["item"] = p.problem_id.astype(str) + "|" + p.problem_part.fillna("").astype(str)
    return p.sort_values(["student_id", "time"], kind="stable")


def _match_arms(a, metadata, experiment_rows):
    for left, right in PAIRS:
        pair = f"{left} vs. {right}"
        g = experiment_rows[experiment_rows.independent_measure_pair.eq(pair)]
        if g.empty:
            continue
        mapping = {}
        for z, name in enumerate((left, right)):
            col = name.replace(" PTM", " Problems Required For Mastery")
            for raw in metadata[col].replace(" ", "").lower().split(","):
                require(raw not in mapping, "Overlapping arm mapping")
                mapping[raw] = z
        z = a.raw.map(mapping)
        overlap = g[g.student_id.isin(a.index)]
        require(
            len(overlap) and overlap.student_id.map(z).eq(overlap.condition).all(),
            f"Source condition mapping mismatch in {pair}",
        )
        require(set(a.raw[z.notna()]) == set(overlap.student_id.map(a.raw)), "Unverified raw arm")
        return pair, z
    raise ValueError("Unrecognized supported trial contrast")


def _trial(exp, meta, source, audit, arms):
    a, row = _assign(exp)
    audit.append(row)
    if meta.dependent_measure != "posttest":
        row["status"] = "different_endpoint"
        return
    p = _posttest(exp, a)
    valid = p[p.time.notna() & p.correct.notna()]
    n2 = valid.groupby("student_id").problem_id.nunique().reindex(a.index, fill_value=0).ge(2)
    row["min_raw_arm_two"] = n2.groupby(a.raw).sum().min()
    row["common_items"] = valid.groupby("problem_id").raw.nunique().eq(a.raw.nunique()).sum()
    if a.raw.nunique() < 2 or row["min_raw_arm_two"] < 30 or row["common_items"] < 2:
        row["status"] = "low_support"
        return
    if (
        p.time.isna().any()
        or p.problem_id.isna().any()
        or p.duplicated(["student_id", "time"]).any()
    ):
        row["status"] = "ambiguous_order"
        return
    n = p.item.nunique()
    seq = p.groupby("student_id").item.agg(tuple)
    complete = seq[seq.str.len().eq(n)]
    if (
        complete.empty
        or len(set(complete.iloc[0])) != n
        or not all(x == complete.iloc[0][: len(x)] for x in seq)
    ):
        row["status"] = "no_shared_order"
        return
    row["ordered_items"] = ",".join(complete.iloc[0])
    start = p.student_id.map(pd.to_datetime(a.start_time, format="mixed", utc=True))
    end = p.student_id.map(pd.to_datetime(a.end_time, format="mixed", utc=True))
    row["outside_assignment"] = (start.isna() | p.time.lt(start) | p.time.gt(end)).sum()
    if row["outside_assignment"]:
        row["status"] = "invalid_time_window"
        return
    groups = p.groupby("student_id")
    p["rank"] = groups.cumcount()
    counts = groups.size().reindex(a.index, fill_value=0)
    totals = groups.correct.sum().reindex(a.index, fill_value=0)
    row["count_mismatch"] = (~counts.eq(a.posttest_problem_count.fillna(0))).sum()
    row["score_mismatch"] = (~totals.eq(a.posttest_correct.fillna(0))).sum()
    row["ambiguous_score"] = (
        p.correct.isna() & (p.first_answer.notna() | p.attempt_count.ne(0))
    ).sum()
    if row["count_mismatch"] or row["score_mismatch"] or row["ambiguous_score"]:
        row["status"] = "incomplete_logs"
        return
    scored = (
        p.pivot(index="student_id", columns="rank", values="correct")
        .reindex(a.index)
        .astype(float)
        .to_numpy()
    )
    reached = np.arange(n)[None, :] < counts.to_numpy()[:, None]
    full = pd.Series(np.isfinite(scored).all(axis=1), index=a.index)
    row["min_raw_arm_complete"] = full.groupby(a.raw).sum().min()
    if row["min_raw_arm_complete"] < 30:
        row["status"] = "low_complete_support"
        return
    pair, z = _match_arms(a, meta, source)
    for raw, g in a.groupby("raw"):
        arms.append(
            dict(
                experiment=exp,
                contrast=pair,
                raw=raw,
                arm=z.loc[g.index[0]],
                assigned=len(g),
                complete=full.loc[g.index].sum(),
            )
        )
    chosen = z.notna().to_numpy()
    row.update(
        contrast=pair,
        included=chosen.sum(),
        excluded_other_arm=(~chosen).sum(),
        broken_video=bool(meta["Broken Videos"] == 1),
        status="included",
        length=n,
    )
    prior = _read(exp + "/priors", ["student_id", "class_id", *PRIORS]).set_index(
        "student_id", verify_integrity=True
    )
    classes = prior.class_id.reindex(a.index)
    mix = z[chosen].groupby(classes[chosen]).nunique()
    row.update(
        classes=len(mix),
        mixed_classes=int(mix.eq(2).sum()),
        missing_class=int(classes[chosen].isna().sum()),
    )
    require(row["mixed_classes"] > 0, f"{exp} has no within-class treatment variation")
    x = prior.reindex(a.index)[PRIORS].to_numpy(float)
    scores = scored[chosen]
    observed = np.ones_like(scores, dtype=bool)
    data = Panel(
        exp,
        a.index.to_numpy()[chosen],
        z[chosen].to_numpy(int),
        x[chosen],
        np.nan_to_num(scores),
        observed,
        observed,
        reached[chosen],
        np.isfinite(scores),
    )
    data.validate()
    return data


def posttests(out):
    ds = "assistments_rct88"
    benchmark, _ = load_benchmark_data(ds, ROOT / DATASET_DIRS[ds])
    trials, source = build_tasks(benchmark, min_n=100, min_arm=30)
    metadata = _read("experiment_conditions").set_index("experiment_id")
    audit, arms, data = [], [], []
    for exp in sorted(trials.experiment_id.unique()):
        g = _trial(exp, metadata.loc[exp], source[source.experiment_id.eq(exp)], audit, arms)
        if g is not None:
            data.append(g)
    pd.DataFrame(audit).to_csv(out / "e7_eligibility.csv", index=False)
    pd.DataFrame(arms).to_csv(out / "e7_assignment.csv", index=False)
    require(
        len(audit) == 44
        and len(data) == 11
        and sum(len(p.y) for p in data) == 16739
        and any(p.name == "PSA59VC" and len(p.y) == 2109 for p in data),
        "RCT88 data differ from the frozen source",
    )
    return data


def download_days():
    if path := os.getenv("VOCABULARY_OSF_CSV"):
        return pd.read_csv(path, usecols=FIELDS)
    for t in range(3):
        try:
            with urllib.request.urlopen(OSF, timeout=45) as response:
                return pd.read_csv(response, usecols=FIELDS)
        except OSError:
            if t == 2:
                raise
            time.sleep(2**t)


def calendar(df):
    require(not df.duplicated(["user", "studyDay"]).any(), "Repeated user-day")
    d = df[df.studyDay.between(1, 19)].sort_values(["user", "studyDay"]).copy()
    require(
        d[FIELDS].notna().all().all() and d.phase.eq(1).all(), "Missing or invalid phase 1 data"
    )
    require(
        d[["learning_event", "lead.learning_event", "plan"]].isin([0, 1]).all().all(),
        "Nonbinary responses",
    )
    require(
        d.app_prompt_use.isin(["plan", "prompt use", "no prompt use"]).all()
        and d.app_prompt_use.eq("plan").eq(d.plan).all(),
        "Unknown exposure code",
    )
    d["opened"] = d.app_prompt_use.ne("no prompt use").astype(int)
    g = d.groupby("user")
    require(
        d.studyDay.eq(g.cumcount() + 1).all(), "Incomplete enrollment or internal calendar gaps"
    )
    following = g.learning_event.shift(-1)
    require(
        (following.isna() | following.eq(d["lead.learning_event"])).all(), "Outcome date mismatch"
    )
    variables = ["opened", "plan", "learning_event"]
    prior = (g[variables].cumsum() - d[variables]).div((d.studyDay - 1).clip(lower=1), axis=0)
    x = np.column_stack(
        [
            d.studyDay,
            d.studyDay.eq(1),
            prior,
            g[variables].shift(1).fillna(0),
            g[variables].shift(2).fillna(0),
            d.studyDay.le(2),
        ]
    ).astype(float)
    y = np.column_stack([g["lead.learning_event"].shift(-k) for k in range(3)])
    design = d.studyDay.to_numpy()[:, None] + np.arange(3) <= 19
    use = d.opened.eq(1).to_numpy()
    observed = np.isfinite(y[use])
    panel = Panel(
        "OpenedDay",
        d.user.to_numpy()[use],
        d.plan.to_numpy()[use],
        x[use],
        np.nan_to_num(y[use]),
        observed,
        design[use],
        observed,
        observed,
    )
    return panel, d


def days(out):
    df = download_days()
    data, d = calendar(df)
    require(
        len(df) == 12949
        and df.user.nunique() == 357
        and len(d) == 6546
        and d.app_prompt_use.value_counts().to_dict()
        == {"plan": 2486, "prompt use": 2566, "no prompt use": 1494},
        "Unexpected OSF release",
    )
    data.validate()
    rows = d.groupby("studyDay").agg(
        records=("user", "size"), opened=("opened", "sum"), seen=("plan", "sum")
    )
    rows["stopped_or_missing"] = df.user.nunique() - rows.records
    rows["unopened"] = rows.records - rows.opened
    rows["open_no_plan"] = rows.opened - rows.seen
    rows["p_seen_if_open"] = rows.seen / rows.opened
    rows.to_csv(out / "e8_availability.csv")
    return [data]
