import unittest

import numpy as np
import pandas as pd

from scripts.revision.rct import load_sources, prepare, settings
from scripts.revision.rct_endpoints import original_measure
from scripts.revision.rct_scores import (
    CELL,
    aggregate,
    experiment_draws,
    student_matrices,
    task_errors,
)


class RctProtocolTests(unittest.TestCase):
    def test_train_evaluation_isolation(self):
        config = settings(True)
        sources, audit, _, _ = load_sources(config)
        self.assertEqual(audit.participant_overlap.max(), 0)
        _, rows = next(iter(sources.values()))
        before = prepare(rows, 0, True)
        changed = rows.copy()
        changed.loc[
            changed.fold.eq(0), ["condition", "y_binary", "normalized_student_learning"]
        ] = 1
        changed["Z-Scored Mastery Speed"] = changed.y_binary
        after = prepare(changed, 0, True)
        pd.testing.assert_frame_equal(before[0], after[0])
        pd.testing.assert_frame_equal(before[1], after[1])
        pd.testing.assert_series_equal(before[2].threshold, after[2].threshold)
        np.testing.assert_array_equal(before[3], after[3])
        self.assertEqual(before[4], after[4])
        self.assertTrue((before[1][["condition", "y_binary"]] == 0).all().all())
        for cutoff in (False, True):
            heldout = prepare(rows, 0, cutoff)[2]
            self.assertEqual(heldout.y_binary.dtype, np.float64)
        self.assertNotIn("Z-Scored Mastery Speed", after[4]["feature_columns"])

    def test_single_neural_configuration(self):
        config = settings(False)
        self.assertNotIn("generators", config)
        self.assertEqual(config["seeds"], [42, 43, 44])
        model = config["knobs"]["scm_causal"]
        self.assertEqual((model["epochs_a"], model["epochs_b"], model["epochs_c"]), (40, 0, 0))
        self.assertEqual(model["y_head_mode"], "factorized_binary_treatment")
        self.assertEqual(model["d_k"], 16)
        self.assertEqual(model["w_adv"], 0.0)
        self.assertEqual(model["w_do"], 0.0)

    def test_allocation_and_task_weights(self):
        meta = pd.DataFrame({"dataset": ["a"] * 3, "experiment_id": [1, 1, 2]})
        matrix, n = experiment_draws(meta, 100, np.random.default_rng(1))
        self.assertEqual(n, 2)
        np.testing.assert_allclose(matrix.sum(axis=-1), 1)
        np.testing.assert_allclose(matrix[:, 0], matrix[:, 1])
        values = np.array([[0.1, 0.01, 0, 0], [0.3, 0.09, 0, 0], [0.4, 0.16, 0, 0]])[
            :, None, None, :
        ]
        source = aggregate(values, np.array([0.25, 0.25, 0.5]))
        np.testing.assert_allclose(source[0, 0], [0.3, np.sqrt(0.105), 0, 0])

    def test_decision_and_regret_use_selected_arm(self):
        arms = np.array([[0.3, 0.3], [0.3, 0.1], [0.1, 0.4]])[None, :, None, None, :]
        means = np.array([[[0.5, 0.1], [0.1, 0.3], [0.1, 0.5]]])
        weights = np.array([[1.0, 1.0, 2.0]])
        expected = [[[[0.25, 0.085, 0.15, 0.15]]]]
        errors = task_errors(arms, means, weights)
        np.testing.assert_allclose(errors, expected, atol=1e-12)
        repeated = task_errors(arms, np.stack([means, means]), np.stack([weights, weights]))
        np.testing.assert_allclose(repeated, np.stack([errors, errors]))

    def test_shared_weights_within_source(self):
        rows = pd.DataFrame(
            dict(
                dataset=["a", "a", "b"],
                task_key=["x", "y", "z"],
                fold=0,
                student_id="1",
                condition=0,
                y_binary=[1, 0, 1],
            )
        )
        cells = pd.MultiIndex.from_frame(rows[CELL])
        counts, sums = student_matrices(rows, cells)
        np.testing.assert_allclose(counts @ [3.0, 5.0], [3, 0, 3, 0, 5, 0])
        np.testing.assert_allclose(sums @ [3.0, 5.0], [3, 0, 0, 0, 5, 0])

    def test_unobserved_raw_response_is_missing(self):
        log = pd.DataFrame(
            dict(
                student_id=["a", "b", "c", "c"],
                posttest_problem_count=[2, 0, 2, 1],
                posttest_correct=[1, 0, 2, 1],
            )
        )
        values = original_measure(log, "posttest")
        self.assertEqual(values.loc["a"], 0.5)
        self.assertTrue(np.isnan(values.loc["b"]))
        self.assertNotIn("c", values)
