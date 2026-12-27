import unittest

import numpy as np
import pandas as pd

from scripts.revision.longitudinal_data import Panel, _match_arms, calendar
from scripts.revision.longitudinal_models import direct, pooled, pulse, standardize
from scripts.revision.longitudinal_scores import (
    _fold_arrays,
    centered_fit,
    cluster_weights,
    coverage,
)


def sample():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, (240, 3)).astype(float)
    observed = np.ones_like(y, dtype=bool)
    return Panel(
        "trial",
        np.arange(240),
        rng.integers(0, 2, 240),
        rng.normal(size=(240, 3)),
        y,
        observed,
        observed,
        observed.copy(),
        observed.copy(),
    )


class LongitudinalTests(unittest.TestCase):
    def test_exposure_at_index_only(self):
        np.testing.assert_array_equal(pulse([0, 1], 3), [[0, 2, 2], [1, 2, 2]])
        a = pd.DataFrame({"raw": ["control", "treatment"]}, index=[2, 3])
        mapping = {"Multiple Choice": "treatment", "Fill-In": "control"}
        rows = pd.DataFrame(
            dict(
                student_id=[2, 3],
                condition=[1, 0],
                independent_measure_pair="Multiple Choice vs. Fill-In",
            )
        )
        _, z = _match_arms(a, mapping, rows)
        self.assertEqual(z.to_list(), [1, 0])
        rows["condition"] = 1 - rows.condition
        with self.assertRaisesRegex(ValueError, "mismatch"):
            _match_arms(a, mapping, rows)

    def test_future_does_not_enter_predictors(self):
        p = sample()
        f = p.folds
        test = f == 0

        def extract():
            train, _, x, rank = pooled([p], [f], 0)
            pred = direct(p, standardize(p.x, ~test), test)
            return train.Y.numpy(), train.T.numpy(), x, rank, pred

        before = extract()
        p.y[test] = 1 - p.y[test]
        p.arm[test] = 1 - p.arm[test]
        p.observed[test] = False
        for a, b in zip(before, extract()):
            np.testing.assert_array_equal(a, b)

    def test_recorded_outcome_denominator_and_bounds(self):
        p = sample()
        idx = p.arm == 1
        p.y[idx, 1] = 0
        p.scored[np.flatnonzero(idx)[:20], 1] = False
        rows, diff = coverage(p, np.ones((4, len(p.y))))
        self.assertEqual(rows[3]["unscored"], 20)
        self.assertEqual(rows[3]["eligible"], idx.sum())
        self.assertEqual(rows[3]["recorded_correct"], 0)
        self.assertAlmostEqual(
            diff[1]["missing_response_upper"] - diff[1]["missing_response_lower"], 20 / idx.sum()
        )

    def test_contiguous_open_days_and_lead(self):
        raw = pd.DataFrame(
            {
                "user": 1,
                "studyDay": [0, 1, 2, 3],
                "phase": 1,
                "plan": [0, 1, 0, 0],
                "app_prompt_use": ["prompt use", "plan", "no prompt use", "prompt use"],
                "learning_event": [0, 0, 1, 0],
                "lead.learning_event": [0, 1, 0, 1],
            }
        )
        p, _ = calendar(raw)
        self.assertEqual(p.arm.tolist(), [1, 0])
        np.testing.assert_array_equal(p.y[0], [1, 0, 1])
        np.testing.assert_array_equal(p.observed[1], [True, False, False])
        self.assertTrue(p.design[1].all())
        changed = raw.copy()
        changed.loc[1, "learning_event"] = 1
        changed.loc[1, "plan"] = 0
        changed.loc[1, "app_prompt_use"] = "prompt use"
        np.testing.assert_array_equal(p.x[0], calendar(changed)[0].x[0])
        with self.assertRaisesRegex(ValueError, "gaps"):
            calendar(raw.drop(index=2))
        raw.loc[2, "learning_event"] = 0
        with self.assertRaisesRegex(ValueError, "date"):
            calendar(raw)

    def test_cluster_bootstrap_and_exact_curve(self):
        w = cluster_weights(np.array([1, 2, 1, 3]), 10)
        np.testing.assert_array_equal(w[:, 0], w[:, 2])
        p = sample()
        p.y[:] = p.arm[:, None]
        f = p.folds == 0
        y = np.zeros((3, *p.y.shape, 2))
        y[..., 1] = 1.0
        _, ref, pred = _fold_arrays(p, cluster_weights(p.subject[f], 10), f, {"example": y})
        np.testing.assert_array_equal(pred["example"].shape, (3, 11, 3))
        np.testing.assert_allclose(pred["example"] - ref, 0.0)
        result = centered_fit(p.x, p.arm, p.y[:, 0], p.subject)
        self.assertAlmostEqual(result["estimate"], 1.0)
        self.assertAlmostEqual(result["se"], 0.0)
