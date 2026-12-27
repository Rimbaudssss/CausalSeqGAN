"""Prepare temporally ordered prediction pairs and independent exposure histories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_SEED = 20261225
SPLITS = ("train", "val", "test")
LIMIT = 30
COURSE = ["code_module", "code_presentation"]
ENROLMENT = [*COURSE, "id_student"]
INPUTS = {
    "assist09": ["assist09/skill_builder_data.csv"],
    "statics": ["statics2011/AllData_student_step_2011F.csv"],
    "oulad": [
        "oulad/" + name + ".csv"
        for name in ("assessments", "studentRegistration", "studentAssessment", "vle", "studentVle")
    ],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def student_split(ids: pd.Series, seed: int = SPLIT_SEED) -> pd.DataFrame:
    students = np.sort(ids.drop_duplicates().to_numpy())
    if len(students) < 10 or ids.isna().any():
        raise ValueError("Require nonmissing student identifiers and at least 10 students")
    np.random.default_rng(seed).shuffle(students)
    rank = np.arange(len(students))
    group = np.select([rank < int(0.7 * len(rank)), rank < int(0.8 * len(rank))], [0, 1], 2)
    return pd.DataFrame({"learner_group": rank, "split": group}, index=students)


def next_outcome(events: pd.DataFrame, info: dict) -> pd.DataFrame:
    """Keep terminal actions for coverage. Exclude them from the prediction corpus."""
    grouped = events.groupby("episode", sort=False)
    events["Y"] = grouped["observed"].shift(-1)
    follow = events.Y.notna()
    info["continuation_by_action"] = {}
    for arm in (0, 1):
        mask = events["T"].eq(arm)
        denom = int(mask.sum())
        info["continuation_by_action"][arm] = {
            "total": denom,
            "continued": int((mask & follow).sum()),
            "rate": float(follow[mask].mean()) if denom else None,
        }
    return events


def assist_events(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = [
        "order_id",
        "user_id",
        "assignment_id",
        "problem_id",
        "original",
        "correct",
        "hint_count",
    ]
    if raw[required].isna().any().any() or raw["hint_count"].lt(0).any():
        raise ValueError("Invalid ASSIST09 ordering, exposure or outcome")
    grouped = raw.groupby("order_id", sort=False)
    if grouped[required[1:]].nunique().gt(1).any().any():
        raise ValueError("Conflicting ASSIST09 event rows")
    original = raw[raw.original.eq(1)]
    events = original.drop_duplicates("order_id").copy()
    skill = original[["order_id", "skill_id"]].dropna().drop_duplicates()
    skill["skill_id"] = skill.skill_id.astype("int64").astype(str)
    tags = skill.sort_values(["order_id", "skill_id"]).groupby("order_id").skill_id.agg("|".join)
    events["context"] = events.order_id.map(tags).fillna("untagged")
    events = events.sort_values(["user_id", "assignment_id", "order_id"])
    keys = ["user_id", "assignment_id"]
    before = len(events)
    events = events.drop_duplicates([*keys, "problem_id"], keep="first").copy()
    events["episode"] = events.groupby(keys, sort=False).ngroup()
    events["student"] = events.user_id
    events["T"] = events.hint_count.gt(0).astype(int)
    events["observed"] = events.correct
    info = {
        "source_rows": len(raw),
        "original_rows": len(original),
        "unique_original_events": before,
        "repeat_problem_removed": before - len(events),
        "untagged": int(events.context.eq("untagged").sum()),
        "same_event_positives_with_hint": int((events.correct.eq(1) & events["T"].eq(1)).sum()),
        "same_event_n_with_hint": int(events["T"].sum()),
    }
    events = next_outcome(events, info)
    next_tag = events.groupby("episode", sort=False).context.shift(-1)
    same = events.context.eq(next_tag) & events.context.ne("untagged")
    info["next_same_tag"] = {
        arm: {
            "n": int((same & events["T"].eq(arm)).sum()),
            "positive": int(events.loc[same & events["T"].eq(arm), "Y"].sum()),
        }
        for arm in (0, 1)
    }
    return events[["student", "episode", "context", "T", "Y", "observed"]], info


def read_assist(path: Path):
    raw = pd.read_csv(
        path,
        encoding="latin1",
        usecols=[
            "order_id",
            "user_id",
            "assignment_id",
            "problem_id",
            "original",
            "correct",
            "hint_count",
            "skill_id",
        ],
    )
    return assist_events(raw)


def statics_events(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    keys = ["Anon Student Id", "Problem Hierarchy", "Problem Name", "Problem View"]
    if raw[[*keys, "Row", "Step Name", "Hints", "First Attempt"]].isna().any().any():
        raise ValueError("Missing Statics student, step or outcome")
    if (
        not raw["First Attempt"].isin(["correct", "incorrect", "hint"]).all()
        or raw.Hints.lt(0).any()
    ):
        raise ValueError("Invalid Statics action or outcome coding")
    events = raw.copy()
    for col in ["Step Start Time", "First Transaction Time", "Step End Time"]:
        events[col] = pd.to_datetime(events[col], format="%Y/%m/%d %H:%M", errors="coerce")
    events = events.sort_values([*keys, "First Transaction Time", "Row"])
    duplicate = events.duplicated([*keys, "Step Name"], keep=False)
    start, first, end = (
        events[k] for k in ["Step Start Time", "First Transaction Time", "Step End Time"]
    )
    valid = start.le(first) & first.le(end) & ~duplicate
    same_view = events.groupby(keys, sort=False).cumcount().gt(0)
    # A tied minute does not establish that the target attempt followed the hint.
    linked = (
        same_view
        & valid
        & valid.shift(1, fill_value=False)
        & start.ge(end.shift(1))
        & first.gt(end.shift(1))
    )
    events["episode"] = (~linked).cumsum()
    events = events.loc[valid].copy()
    events["student"] = events["Anon Student Id"]
    events["context"] = events["Problem Name"] + "|" + events["Step Name"]
    events["T"] = events.Hints.gt(0).astype(int)
    events["observed"] = events["First Attempt"].eq("correct").astype(int)
    info = {
        "source_rows": len(raw),
        "duplicate_steps": int(duplicate.sum()),
        "invalid_or_duplicate": int((~valid).sum()),
        "strict_links": int(linked.sum()),
        "within_view_breaks": int((same_view & ~linked).sum()),
    }
    events = next_outcome(events, info)
    return events[["student", "episode", "context", "T", "Y", "observed"]], info


def read_statics(path: Path):
    raw = pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=[
            "Anon Student Id",
            "Row",
            "Problem Hierarchy",
            "Problem Name",
            "Problem View",
            "Step Name",
            "Step Start Time",
            "First Transaction Time",
            "Step End Time",
            "First Attempt",
            "Hints",
        ],
    )
    return statics_events(raw)


def assessment_calendar(assessments: pd.DataFrame) -> pd.DataFrame:
    schedule = assessments.loc[assessments.assessment_type.eq("TMA")].copy()
    if schedule.date.isna().any():
        raise ValueError("TMA date missing")
    schedule["date"] = schedule.date.astype(int)
    schedule = schedule.sort_values([*COURSE, "date", "id_assessment"])
    schedule["ordinal"] = schedule.groupby(COURSE).cumcount() + 1
    keep = []
    for _, course in schedule.groupby(COURSE):
        last = -np.inf
        for idx, due in course.date.items():
            if due - 13 > last:
                keep.append(idx)
                last = due
    schedule = schedule.loc[keep].copy()
    schedule["slot"] = schedule.groupby(COURSE).cumcount()
    return schedule


def clicked_resources(path: Path, schedule: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    selected = sites.loc[sites.activity_type.isin(["resource", "oucontent"]), [*COURSE, "id_site"]]
    if selected.duplicated([*COURSE, "id_site"]).any():
        raise ValueError("Ambiguous VLE site key")
    dates = pd.concat(
        [schedule[[*COURSE, "id_assessment"]].assign(date=schedule.date - k) for k in range(7, 14)],
        ignore_index=True,
    )
    hits = []
    target_columns = ["id_assessment", "id_student"]
    for chunk in pd.read_csv(
        path, na_values="?", chunksize=250_000, usecols=[*ENROLMENT, "id_site", "date", "sum_click"]
    ):
        if chunk.isna().any().any() or chunk.sum_click.lt(0).any():
            raise ValueError("Missing or invalid VLE entry")
        rows = chunk.loc[chunk.sum_click.gt(0) & chunk.id_site.isin(selected.id_site)]
        rows = rows.merge(selected, on=[*COURSE, "id_site"], how="inner", validate="many_to_one")
        rows = rows.merge(dates, on=[*COURSE, "date"], how="inner", validate="many_to_one")
        hits.append(rows[target_columns].drop_duplicates())
    return pd.concat(hits, ignore_index=True).drop_duplicates().assign(T=1)


def oulad_events(
    schedule: pd.DataFrame,
    registration: pd.DataFrame,
    submissions: pd.DataFrame,
    clicks: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    if registration.duplicated(ENROLMENT).any():
        raise ValueError("Ambiguous OULAD registration")
    join = ["id_assessment", "id_student"]
    rows = registration.merge(schedule, on=COURSE, how="inner")
    rows = rows.merge(submissions, on=join, how="left", validate="one_to_one", indicator=True)
    submitted = rows["_merge"].eq("both")
    if (submitted & rows.date_submitted.isna()).any():
        raise ValueError("Missing OULAD submission date")
    rows = rows.merge(clicks, on=join, how="left", validate="one_to_one")
    rows["T"] = rows["T"].fillna(0).astype(int)
    start, landmark, due = rows.date - 13, rows.date - 7, rows.date
    enrolled = rows.date_registration.lt(start) & (
        rows.date_unregistration.isna() | rows.date_unregistration.ge(start)
    )
    excluded = rows.is_banked.eq(1) | rows.date_submitted.lt(start)
    risk = enrolled & ~excluded
    early = risk & rows.date_submitted.le(landmark)
    withdrawn = risk & rows.date_unregistration.le(landmark)
    active = risk & ~early & ~withdrawn
    timely = rows.date_submitted.gt(landmark) & rows.date_submitted.le(due)
    unknown = active & timely & rows.score.isna()
    # The task is an on-time submission meeting the study's grade threshold.
    rows["Y"] = (timely & rows.score.ge(40)).astype(float).where(active & ~unknown)
    rows["observed"] = np.nan
    rows["context"] = (
        rows.code_module + "|" + rows.code_presentation + "|" + rows.ordinal.astype(str)
    )
    rows["student"] = rows.id_student
    rows = rows.loc[risk].sort_values([*ENROLMENT, "slot"]).copy()
    rows["episode"] = rows.groupby(ENROLMENT, sort=False).slot.diff().ne(1).cumsum()
    info = {
        "tma_count": len(schedule),
        "registration_assessment_pairs": len(risk),
        "eligible_at_start": int(risk.sum()),
        "early_competing": int(early.sum()),
        "early_fraction": float(early.sum() / risk.sum()) if risk.any() else None,
        "withdrawn_before_landmark": int(withdrawn.sum()),
        "landmark_risk": int(active.sum()),
        "unknown_timely_grade": int(unknown.sum()),
        "no_submission": int((active & ~submitted).sum()),
        "late_submission": int((active & submitted & ~timely).sum()),
        "timely_submission": int((active & timely).sum()),
    }
    return rows[["student", "episode", "context", "T", "Y", "observed"]], info


def read_oulad(path: Path):
    def read(name):
        return pd.read_csv(path / (name + ".csv"), na_values="?")

    schedule = assessment_calendar(read("assessments"))
    clicks = clicked_resources(path / "studentVle.csv", schedule, read("vle"))
    return oulad_events(schedule, read("studentRegistration"), read("studentAssessment"), clicks)


def pack(rows: pd.DataFrame, *, coverage: bool) -> tuple[dict[str, np.ndarray], dict]:
    data = rows.reset_index(drop=True).copy()
    if not coverage:
        # Excluded windows interrupt an episode. Do not join two observations across a gap.
        cut = data.episode.ne(data.episode.shift()) | data.Y.shift().isna()
        data["episode"] = cut.cumsum()
        data = data.loc[data.Y.notna()].copy()
    data["step"] = data.groupby("episode", sort=False).cumcount()
    data = data.loc[data.step.lt(LIMIT)].copy()
    if data.empty or not data["T"].isin([0, 1]).all():
        raise ValueError("Missing episodes or invalid action")
    if not coverage and not data.Y.isin([0, 1]).all():
        raise ValueError("Invalid prediction label")
    keys = data[["episode", "learner_group", "split"]].drop_duplicates()
    if keys.episode.duplicated().any():
        raise ValueError("Episode spans students or splits")
    episode = pd.factorize(data.episode, sort=False)[0]
    step = data.step.to_numpy()
    shape = (len(keys), int(step.max() + 1))
    tokens = sorted(data.loc[data.split.eq(0), "context"].unique())
    vocab = {key: i + 2 for i, key in enumerate(tokens)}
    arrays = {
        "X": np.ones((shape[0], 1), dtype=np.float32),
        "learner_group": keys.learner_group.to_numpy(dtype=np.int64),
    }
    for key, values, dtype in [
        ("A", data.context.map(vocab).fillna(1).astype(int), np.int64),
        ("T", data["T"], np.int64),
        ("M", np.ones(len(data)), np.float32),
        ("observed" if coverage else "Y", data.observed if coverage else data.Y, np.float32),
    ]:
        matrix = np.zeros(shape, dtype=dtype)
        matrix[episode, step] = values
        arrays[key] = matrix
    counts = {}
    for i, name in enumerate(SPLITS):
        idx = np.flatnonzero(keys.split.to_numpy() == i)
        if not len(idx):
            raise ValueError("Empty student partition")
        arrays[name + "_idx"] = idx
        counts[name] = {
            "students": int(keys.iloc[idx].learner_group.nunique()),
            "episodes": len(idx),
            "events": int(arrays["M"][idx].sum()),
            "action_1": int(arrays["T"][idx].sum()),
            "unknown_contexts": int((arrays["A"][idx] == 1).sum()),
        }
    return arrays, {"split_counts": counts, "max_length": shape[1], "context_vocabulary": vocab}


def save_arrays(path: Path, arrays: dict):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


def prepare(name: str, raw: Path, out: Path):
    paths = [raw / f for f in INPUTS[name]]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing original source {path}")
    readers = {"assist09": read_assist, "statics": read_statics, "oulad": read_oulad}
    events, meta = readers[name](paths[0].parent if name == "oulad" else paths[0])
    groups = student_split(events.student)
    rows = events.join(groups, on="student", validate="many_to_one")
    meta.update(
        dataset=name, split_seed=SPLIT_SEED, source_sha256={f.name: sha256(f) for f in paths}
    )
    for coverage in (True, False):
        arrays, details = pack(rows, coverage=coverage)
        path = out / (name + ("_coverage" if coverage else "") + ".npz")
        save_arrays(path, arrays)
        details["sha256"] = sha256(path)
        meta["coverage" if coverage else "prediction"] = details
    meta["prediction"]["propensity_y_lag"] = 2 if name != "oulad" else None
    target = out / (name + ".json")
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, target)
    print(name, meta["prediction"]["split_counts"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=tuple(INPUTS), default=list(INPUTS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--support-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.support_only:
        for name in args.datasets:
            prepare(name, args.raw, args.out)
    if not args.prepare_only:
        from scripts.revision.observations_support import evaluate_support

        for name in args.datasets:
            evaluate_support(name, args.out)


if __name__ == "__main__":
    main()
