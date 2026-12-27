import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.revision.observations import (
    assessment_calendar,
    assist_events,
    clicked_resources,
    oulad_events,
    pack,
    statics_events,
    student_split,
)
from scripts.revision.observations_support import design, schedules, support_rows


def calendar():
    return assessment_calendar(
        pd.DataFrame(
            {
                "code_module": "AAA",
                "code_presentation": "2014B",
                "assessment_type": "TMA",
                "id_assessment": [1, 2, 3],
                "date": [20, 33, 34],
            }
        )
    )


class ObservationTests(unittest.TestCase):
    def test_assist_separates_original_problems_assignments_and_students(self):
        raw = pd.DataFrame(
            {
                "order_id": [1, 1, 2, 3, 4, 5, 6],
                "user_id": [7] * 6 + [9],
                "assignment_id": [1, 1, 1, 1, 1, 2, 1],
                "problem_id": [10, 10, 11, 10, 12, 13, 14],
                "original": [1, 1, 0, 1, 1, 1, 1],
                "correct": [0, 0, 0, 0, 1, 0, 1],
                "hint_count": [2, 2, 0, 2, 0, 2, 0],
                "skill_id": [4, 2, 7, 4, 2, np.nan, 3],
            }
        )
        events, meta = assist_events(raw.sample(frac=1, random_state=1))
        assert events.context.tolist() == ["2|4", "2", "untagged", "3"]
        assert events.iloc[0]["T"] == events.iloc[0].Y == 1
        assert events.Y.isna().sum() == 3
        assert meta["repeat_problem_removed"] == 1
        raw.loc[0, "correct"] = 1
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            assist_events(raw)

    def test_statics_excludes_ties_and_overlap(self):
        raw = pd.DataFrame(
            {
                "Row": np.arange(7),
                "Anon Student Id": "s",
                "Problem Hierarchy": "h",
                "Problem Name": "q",
                "Problem View": [1] * 6 + [2],
                "Step Name": list("abcdefg"),
                "Hints": [1, 0, 0, 0, 0, 0, 0],
                "First Attempt": [
                    "hint",
                    "correct",
                    "incorrect",
                    "correct",
                    "correct",
                    "incorrect",
                    "correct",
                ],
            }
        )
        for column, minutes in [
            ("Step Start Time", [0, 1, 2, 3, 4, 6, 7]),
            ("First Transaction Time", [1, 2, 2, 3, 5, 6, 7]),
            ("Step End Time", [1, 2, 2, 5, 5, 6, 7]),
        ]:
            raw[column] = [f"2011/02/03 10:{m:02}" for m in minutes]
        events, meta = statics_events(raw)
        assert meta["strict_links"] == 3
        np.testing.assert_equal(events.Y.to_numpy(), [1, np.nan, 1, np.nan, 0, np.nan, np.nan])

    def test_oulad_resource_dates_and_site_join(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        schedule = calendar()
        assert schedule.id_assessment.tolist() == [1, 3]
        sites = pd.DataFrame(
            {
                "code_module": ["AAA", "AAA", "BBB"],
                "code_presentation": "2014B",
                "activity_type": ["resource", "forumng", "oucontent"],
                "id_site": [1, 2, 3],
            }
        )
        rows = pd.DataFrame(
            {
                "id_student": np.arange(7),
                "id_site": [1, 1, 1, 1, 1, 2, 3],
                "code_module": "AAA",
                "code_presentation": "2014B",
                "sum_click": [1, 1, 1, 1, 0, 1, 1],
                "date": [6, 7, 13, 14, 8, 8, 8],
            }
        )
        path = tmp_path / "vle.csv"
        rows.to_csv(path, index=False)
        clicked = clicked_resources(path, schedule, sites)
        assert set(clicked.id_student) == {1, 2}

    def test_oulad_early_submission_dropout_missing_and_late(self):
        reg = pd.DataFrame(
            {
                "id_student": np.arange(10),
                "code_module": "AAA",
                "code_presentation": "2014B",
                "date_registration": [1] * 8 + [7, 1],
                "date_unregistration": [np.nan] * 9 + [13],
            }
        )
        submitted = pd.DataFrame(
            {
                "id_student": np.arange(8),
                "id_assessment": 1,
                "date_submitted": [6, 7, 13, 14, 20, 21, 16, 19],
                "score": [44, 44, 44, 40, 39, 44, np.nan, 100],
                "is_banked": [0] * 7 + [1],
            }
        )
        clicked = pd.DataFrame({"id_assessment": [1], "id_student": [1], "T": [1]})
        events, meta = oulad_events(calendar().iloc[:1], reg, submitted, clicked)
        assert meta["eligible_at_start"] == 7
        assert meta["early_competing"] == 2
        assert meta["landmark_risk"] == 4
        assert meta["unknown_timely_grade"] == 1
        assert events.observed.isna().all()
        np.testing.assert_equal(events.Y.to_numpy(), [np.nan, np.nan, 1, 0, 0, np.nan, np.nan])

    def test_pack_interrupts_censored_histories_and_maps_unknown_contexts(self):
        rows = pd.DataFrame(
            {
                "student": np.repeat(np.arange(20), 3),
                "episode": np.repeat(np.arange(20), 3),
                "context": "known",
                "T": 0,
                "Y": np.tile([1, np.nan, 0], 20),
                "observed": 1,
            }
        )
        rows = rows.join(student_split(rows.student), on="student")
        rows.loc[rows.split.ne(0), "context"] = "unseen"
        tasks, _ = pack(rows, coverage=False)
        coverage, _ = pack(rows, coverage=True)
        assert tasks["Y"].shape == (40, 1)
        assert coverage["observed"].shape == (20, 3)
        assert (tasks["A"][tasks["test_idx"]] == 1).all()
        assert (tasks["X"] == 1).all()
        train, test = (tasks["learner_group"][tasks[key]] for key in ("train_idx", "test_idx"))
        assert not np.intersect1d(train, test).size

    def test_exposure_features_never_use_current_action_or_current_outcome(self):
        data = {
            "M": np.ones((1, 4)),
            "A": np.zeros((1, 4)),
            "T": np.array([[1, 0, 0, 1]]),
            "observed": np.array([[1.0, 0, 1, 1]]),
        }
        _, features, _ = design(data, np.array([0]))
        data["T"][0, 1:] = 1
        data["observed"][0, 1:] = np.nan
        _, changed, _ = design(data, np.array([0]))
        np.testing.assert_equal(features[:2], changed[:2])
        assert np.any(features[2:] != changed[2:])

    def test_support_clips_cumulative_weights_and_enforces_contiguity(self):
        a = np.ones((40, 3))
        p = np.full_like(a, 0.5)
        p[0, 1] = 0.001
        p[1:, 2] = 0.001
        groups = np.arange(40)
        raw = support_rows(a, np.ones_like(a), groups, p, "always", np.ones(3), np.inf)
        self.assertAlmostEqual(raw[1]["max_weight"], 2000)
        assert raw[2]["episode_pass"] and not raw[2]["supported"]
        assert raw[2]["h_star"] == 0
        clipped = support_rows(a, np.ones_like(a), groups, p, "always", np.ones(3), 5)
        assert clipped[1]["max_weight"] == 5
        self.assertAlmostEqual(clipped[1]["clip_fraction_matched"], 0.025)
        assert clipped[2]["h_star"] == 2
        repeated = support_rows(a, np.ones_like(a), groups // 2, p, "always", np.ones(3), 5)
        assert repeated[0]["episode_pass"] and repeated[0]["h_star"] is None
        assert schedules(30)["late_on"].sum() == 6
