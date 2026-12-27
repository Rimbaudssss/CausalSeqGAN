import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.revision.utility import (
    auc_influence,
    design,
    evaluate,
    membership_score,
    resamples,
    score,
)


def toy():
    return dict(
        name="dkt",
        train_idx=np.arange(10),
        test_idx=np.arange(10, 15),
        learner_group=np.arange(15),
        M=np.ones((15, 4)),
        X=np.ones((15, 1)),
        A=np.tile([0, 1, 1, 0], (15, 1)),
        T=np.tile([0, 1, 0, 1], (15, 1)),
        Y=np.random.default_rng(8).integers(2, size=(15, 4)),
    )


class UtilityTests(unittest.TestCase):
    def test_history_alignment_and_oulad_grade_embargo(self):
        d = toy()
        idx = np.array([3])
        answers = d["Y"][idx]
        _, x, _ = design(d, idx, answers)
        answers[0, 1:] = 1 - answers[0, 1:]
        _, perturbed, _ = design(d, idx, answers)
        np.testing.assert_equal(x[:2], perturbed[:2])
        assert np.any(x[2:] != perturbed[2:])
        d["name"] = "oulad"
        _, x, _ = design(d, idx, answers)
        _, perturbed, _ = design(d, idx, 1 - answers)
        np.testing.assert_equal(x, perturbed)

    def test_ties_and_student_bootstrap(self):
        y = np.array([0, 1, 1, 0, 1])
        p = np.array([0.0, 0.5, 0.5, 0.5, 1.0])
        groups = np.array([0, 0, 0, 1, 2])
        auc, inf = auc_influence(y, p)
        self.assertAlmostEqual(auc, roc_auc_score(y, p))
        self.assertAlmostEqual(inf.sum(), 0.0)
        metrics, bins = score(y, p, groups, 1, 100)
        self.assertAlmostEqual(metrics["ece"], 0.1)
        assert bins[-1]["observations"] == 1
        draws = []
        for batch in resamples(3, 1, 100):
            for weight in batch:
                draws.append(np.average((y - p) ** 2, weights=weight[groups]))
        self.assertAlmostEqual(metrics["brier_low"], np.quantile(draws, 0.025))
        self.assertAlmostEqual(metrics["brier_high"], np.quantile(draws, 0.975))
        assert score(np.ones_like(y), p, groups, 1, 0)[0]["auc"] is None

    def test_release_hamming_and_control(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        release = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])
        q = np.array([[0, 0, 1, 0], [1, 0, 1, 0], [1, 0, 0, 1]])
        np.testing.assert_equal(membership_score(q, release), [-1, 0, -2])
        d = toy()
        metrics = evaluate(d, d["Y"][d["train_idx"]], None, tmp_path, 1234, 64)
        assert metrics["trtr_auc"] == metrics["tstr_auc"]
        assert metrics["factual_auc"] is None
        assert len(pd.read_csv(tmp_path / "calibration.csv")) == 20
        audit = json.loads((tmp_path / "privacy.json").read_text())
        assert audit["answer_match"]["generated"] == audit["summary_match"]["generated"] == 1
        assert audit["membership"]["auc"] >= 0.5

    def test_malformed_synthesis_and_split_rejected(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        d = toy()
        fake = d["Y"][d["train_idx"]]
        with self.assertRaisesRegex(ValueError, "binary synthetic"):
            evaluate(d, fake + 0.1, None, tmp_path, 1, 10)
        d["learner_group"][-1] = 0
        with self.assertRaisesRegex(ValueError, "shared"):
            evaluate(d, fake, None, tmp_path, 1, 10)
