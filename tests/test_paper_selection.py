import unittest

import numpy as np
import pandas as pd

from scripts.paper_rerun.selection import (
    RCT88,
    SELECTION_SEEDS,
    retention_summary,
    select,
    selected_audit,
    thin_fold,
)
from scripts.revision import rct


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sources, cls.audit, _, _ = rct.load_sources(rct.settings(True))
        _, cls.rows = sources[RCT88]

    def test_probability_rule_and_arm_floor(self):
        cells = pd.DataFrame(dict(task_key="one", condition=np.arange(20) % 2))
        x = np.random.default_rng(30).normal(size=(20, 3)).astype(np.float32)
        kept, stats, _ = select(cells, x, 42)
        np.testing.assert_array_equal(np.flatnonzero(~kept), [0, 2, 7, 15])
        self.assertEqual(stats.iloc[0].restored, 8)
        self.assertEqual(stats.iloc[0].n0_after, 8)
        self.assertEqual(stats.iloc[0].n1_after, 8)
        with self.assertRaisesRegex(ValueError, "task and arm"):
            select(cells.assign(y_binary=0), x, 42)

    def test_selection_independent_of_outcomes_and_heldout_distribution(self):
        rows = self.rows.copy()
        selected, stats, profile = thin_fold(rows, RCT88, 0)
        rows["y_binary"] = 1 - rows.y_binary
        rows["normalized_student_learning"] = 500.0
        rows["assignment_completed"] = 0
        rows.loc[rows.fold.eq(0), "student_prior_average_correctness"] = -999.0
        rows.loc[rows.fold.eq(0), "condition"] = 0
        changed, changed_stats, changed_profile = thin_fold(rows, RCT88, 0)
        self.assertEqual(profile, changed_profile)
        pd.testing.assert_frame_equal(stats, changed_stats)
        pd.testing.assert_frame_equal(
            selected[["task_key", "student_id"]], changed[["task_key", "student_id"]]
        )
        self.assertTrue(set(SELECTION_SEEDS.values()).isdisjoint({42, 43, 44}))

    def test_outcome_cutoff_and_scaling_are_recomputed_after_thinning(self):
        selected, _, _ = thin_fold(self.rows, RCT88, 1)
        train, evaluation, truth, _, transform = rct.prepare(selected, 1, True)
        field = "student_prior_average_correctness"
        retained = selected[selected.fold.ne(1)]
        means = retained.groupby("task_key").normalized_student_learning.mean()
        self.assertAlmostEqual(transform["mean"][field], retained[field].mean())
        np.testing.assert_allclose(truth.threshold, truth.task_key.map(means))
        np.testing.assert_allclose(
            train.y_binary, retained.normalized_student_learning.gt(retained.task_key.map(means))
        )
        self.assertFalse(set(train.student_id) & set(evaluation.student_id))
        pd.testing.assert_frame_equal(
            selected[selected.fold.eq(1)].reset_index(drop=True),
            self.rows[self.rows.fold.eq(1)].reset_index(drop=True),
        )

    def test_fold_accounting(self):
        stats = pd.concat([thin_fold(self.rows, RCT88, f)[1] for f in range(3)])
        result = selected_audit(self.audit, stats)
        self.assertEqual(result.n_eval.sum(), len(self.rows))
        self.assertEqual(result.n_before.sum(), 2 * len(self.rows))
        self.assertTrue((result.n_total == result.n_train + result.n_eval).all())
        self.assertTrue((result.n_train == result.n0_train + result.n1_train).all())
        total = retention_summary(stats).iloc[0]
        self.assertAlmostEqual(total.retention, result.n_train.sum() / result.n_before.sum())
        self.assertEqual(result.selection_seed.nunique(), 3)
