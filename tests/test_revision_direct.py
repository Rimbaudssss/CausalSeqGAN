import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.revision.direct import K, evaluate, history, prefix_weights, ratio_scores


def complete_panel():
    n = 120
    train = (np.arange(n)[:, None] + np.arange(K)) % 3
    test = np.repeat([np.arange(K) < 10, np.arange(K) >= 10, np.zeros(K)], 40, axis=0)
    data = dict(
        X=np.zeros((n * 2, 5)),
        A=np.zeros((n * 2, K)),
        T=np.vstack([train, test]),
        M=np.ones((n * 2, K)),
        Y=np.ones((n * 2, K)),
        train_idx=np.arange(n),
        test_idx=np.arange(n, n * 2),
    )
    return data, np.full((n, K, 3), 1 / 3)


class DirectTests(unittest.TestCase):
    def test_budget_uses_past_only(self):
        a = np.array([[0, 1, 2, 0, 2, 2, 2, 1, 0]])
        y = np.array([[0, 0, 1, 0, 0, 0, 0, 0, 0]])
        past, actions = history(a, y)
        np.testing.assert_array_equal(actions[0, :, 3], [0, 1, 2, 0, 1, 2, 2, 1, 0])
        y[:, 3:] = 1
        a[:, 3:] = 1
        perturbed, updated = history(a, y)
        np.testing.assert_array_equal(actions[:, :4], updated[:, :4])
        np.testing.assert_array_equal(past[:4], perturbed[:4])

    def test_clip_before_normalization_and_no_reentry(self):
        a = np.zeros((3, 2), dtype=int)
        pol = np.zeros((3, 2, 1), dtype=int)
        pol[2, 0, 0] = 1
        prop = np.array([[[0.1, 0.5, 0.4]] * 2, [[0.5, 0.3, 0.2]] * 2, [[0.1, 0.5, 0.4]] * 2])
        w, n, ess, ok, clipped = prefix_weights(a, pol, prop, 5)
        np.testing.assert_allclose(w[:, :, 0], [[5 / 7, 5 / 9], [2 / 7, 4 / 9], [0, 0]])
        np.testing.assert_array_equal(clipped[:, 0], [1, 1])
        np.testing.assert_array_equal(n[:, 0], [2, 2])
        np.testing.assert_allclose(ess[:, 0], [49 / 29, 81 / 41])
        self.assertFalse(ok.any())
        outcomes = np.array([[1.0, 0], [0, 1], [1.0, 1]])[:, :, None]
        np.testing.assert_allclose(ratio_scores(w, outcomes).mean(), (5 / 7 + 4 / 9) / 2)

    def test_constant_reward_and_support(self):
        data, ps = complete_panel()
        with tempfile.TemporaryDirectory() as folder:
            values = evaluate(data, ps, folder, 42)
            self.assertEqual(set(values), {"g_computation", "dr", "ipw"})
            for scores in values.values():
                self.assertEqual(scores.shape, (120, 4))
                np.testing.assert_allclose(scores, 1, atol=1e-10)
            audit = pd.read_csv(Path(folder) / "direct_support.csv")
            self.assertEqual(len(audit), 4 * 4 * K)
            self.assertTrue(audit.prefix_supported.all())

    def test_test_actions_and_responses_cannot_fit_outcome_model(self):
        data, ps = complete_panel()
        rng = np.random.default_rng(141)
        data["Y"][:120] = rng.integers(2, size=(120, K))
        with tempfile.TemporaryDirectory() as folder:
            original = evaluate(data, ps, folder, 42)
            data["Y"][120:] = 0
            data["T"][120:] = 2
            data["A"][120:, 1:] = 31
            updated = evaluate(data, ps, folder, 42)
            np.testing.assert_allclose(original["g_computation"], updated["g_computation"])
            self.assertEqual(set(updated), {"g_computation"})
            summaries = pd.read_csv(Path(folder) / "direct_values.csv")
            self.assertTrue(summaries[["ipw", "dr"]].isna().all().all())
            self.assertFalse(summaries.supported.any())

    def test_disjoint_and_complete_data_required(self):
        data, ps = complete_panel()
        with tempfile.TemporaryDirectory() as folder:
            data["M"][0, 1] = 0
            with self.assertRaisesRegex(ValueError, "fully observed"):
                evaluate(data, ps, folder, 42)
            data["test_idx"] = data["train_idx"]
            with self.assertRaisesRegex(ValueError, "disjoint"):
                evaluate(data, ps, folder, 42)
