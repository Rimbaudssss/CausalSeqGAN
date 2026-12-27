import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.revision.probes import evaluate, states
from src.model.causalseqgan import CausalSeqGAN, CausalSeqGANConfig


def examples(n, feedback=False):
    rng = np.random.default_rng(1900)
    shape = (48, 22)
    data = dict(
        X=rng.normal(size=(48, 3)),
        A=rng.integers(0, 4, shape),
        T=rng.integers(0, n, shape),
        Y=rng.integers(0, 2, shape),
        M=np.ones(shape),
        train_idx=np.arange(36),
        test_idx=np.arange(36, 48),
        name="dkt",
    )
    model = CausalSeqGAN(
        CausalSeqGANConfig(d_x=3, d_k=8, a_vocab_size=4, t_vocab_size=n, use_y_in_dynamics=feedback)
    ).eval()
    return model, data


class ProbeTests(unittest.TestCase):
    def test_pre_action_and_oulad_history(self):
        model, data = examples(2, True)
        data["name"] = "oulad"

        def features():
            torch.manual_seed(1401)
            return states(model, data, data["test_idx"], "cpu", 42)[0]

        before = features()
        data["Y"] = 1 - data["Y"]
        data["T"][:, -1] = 1 - data["T"][:, -1]
        np.testing.assert_array_equal(before, features())

    def test_prefix_gradient_and_positive_control(self):
        model, data = examples(2)
        with tempfile.TemporaryDirectory() as folder:
            result = evaluate(model, data, "cpu", Path(folder), 42, check_prefix=True)
            self.assertTrue((Path(folder) / "probes.json").exists())
        self.assertFalse(model.training)
        self.assertIn("eval_t0", result["prefix"])
        self.assertEqual(len(result["prefix"]), 8)
        for check in result["prefix"].values():
            self.assertEqual(check["gradient_norm"], 0)
            self.assertEqual(check["prefix_loss"], 0)
            self.assertEqual(check["max_state_difference"], 0)
            self.assertGreater(check["next_state_difference"], 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_three_actions_and_student_overlap(self):
        model, data = examples(3)
        with tempfile.TemporaryDirectory() as folder:
            result = evaluate(model, data, "cpu", Path(folder), 44)
            for field in ("k_c", "k_s"):
                self.assertEqual(result[field]["status"], "ok")
                self.assertTrue(0 <= result[field]["auc"] <= 1)
            data["learner_group"] = np.zeros(len(data["T"]))
            with self.assertRaisesRegex(ValueError, "both sides"):
                evaluate(model, data, "cpu", Path(folder), 44)
