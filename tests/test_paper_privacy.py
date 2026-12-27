import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from scripts.paper_rerun import privacy


def cohort():
    rng = np.random.default_rng(17)
    y = rng.integers(2, size=(240, 30))
    return {
        "name": "binary_0_711",
        "X": np.ones((240, 2)),
        "A": np.zeros_like(y),
        "T": np.zeros_like(y),
        "Y": y,
        "M": np.ones_like(y),
        "learner_group": np.arange(240),
        "train_idx": np.arange(120),
        "val_idx": np.arange(120, 140),
        "test_idx": np.arange(140, 240),
    }


class PrivacyTests(unittest.TestCase):
    def test_reconstruction_and_confidence(self):
        y = np.array([[0, 1], [1, 0]])
        p = np.array([[0.2, 0.8], [0.5, 0.4]])
        x = privacy._features(y, p)
        expected = -np.log(np.array([[0.8, 0.8], [0.5, 0.6]]) + 1e-6).mean(axis=1)
        np.testing.assert_allclose(x[:, 0], expected)
        np.testing.assert_allclose(x[:, 1], [0.3, 0.05])

    def test_stratified_attack_holdout(self):
        fit, test = privacy._split(4000, 23)
        self.assertEqual(len(fit), 5600)
        self.assertEqual((fit < 4000).sum(), 2800)
        self.assertEqual((test < 4000).sum(), 1200)
        np.testing.assert_array_equal(np.sort(np.r_[fit, test]), np.arange(8000))

    def test_intervals_with_ties(self):
        scores = np.array([0, 0.5, 1, 0.25, 0.5, 0.5, 0.25, 0.5])
        labels = np.repeat([1, 0], 4)
        result = privacy._attack_metrics(labels, scores, 31, 1000)
        self.assertAlmostEqual(result["attack_auc"], roc_auc_score(labels, scores))
        self.assertAlmostEqual(
            result["attack_balanced_acc"], balanced_accuracy_score(labels, scores >= 0.5)
        )
        ties = privacy._attack_metrics(labels, np.full(len(labels), 0.5), 31, 1000)
        for stat in ["attack_auc", "attack_balanced_acc"]:
            for suffix in ("", "_low", "_high"):
                self.assertEqual(ties[stat + suffix], 0.5)

    def test_query_protocol_and_positive_control(self):
        data = cohort()
        observations = []

        def simulated(model, conditions, ids, device, draws, seed, *, causal, sample=False):
            self.assertEqual(set(conditions), {"X", "A", "T", "M"})
            self.assertEqual(draws, 1)
            self.assertFalse(causal)
            self.assertFalse(np.intersect1d(ids, data["val_idx"]).size)
            observations.append((ids, seed))
            if sample:
                self.assertTrue(np.isin(ids, data["train_idx"]).all())
                return data["Y"][ids], None
            return np.where(ids[:, None] < 120, data["Y"][ids], 0.5), None

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(privacy.simulation, "simulate", side_effect=simulated),
        ):
            output = privacy.evaluate(
                SimpleNamespace(name="crn"), data, Path(tmp), 43, torch.device("cpu"), smoke=True
            )
            saved = json.loads((Path(tmp) / "privacy.json").read_text())
        self.assertEqual(saved, output)
        self.assertEqual(output["attack_fit_per_group"], 70)
        self.assertEqual(output["attack_eval_per_group"], 30)
        self.assertEqual(output["attack_auc"], 1)
        self.assertEqual(output["attack_balanced_acc"], 1)
        for key in ["summary_match", "answer_match"]:
            self.assertEqual(output[key]["generated"], 1)
        self.assertNotEqual(observations[0][1], observations[1][1])
        self.assertEqual(len(np.unique(observations[0][0])), 200)

    def test_unsupported_and_reused_students_rejected(self):
        data = cohort()
        data["name"] = "oulad"
        with self.assertRaisesRegex(ValueError, "limited"):
            privacy.evaluate(None, data, None, 43, torch.device("cpu"))
        data["name"] = "dkt"
        data["learner_group"][-1] = 0
        with self.assertRaisesRegex(ValueError, "distinct students"):
            privacy.evaluate(None, data, None, 43, torch.device("cpu"))
