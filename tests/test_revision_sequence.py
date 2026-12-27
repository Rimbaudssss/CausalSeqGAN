import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.revision import fit, irt, reference, scores, simulation
from scripts.revision.run import schedule
from src.causal_estimators.iptw_msm import IPTWMSM
from src.model.baselines import SeqVAE, SeqVAEConfig
from src.training import window_loss


class SequenceProtocol(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path("configs/revision.json").read_text(encoding="utf8"))
        torch.set_num_threads(2)
        torch.manual_seed(12)

    def test_sustained_target_and_clipping(self):
        t = np.array([[1, 1], [1, 1], [1, 0], [1, 1]])
        y = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])
        m = np.ones_like(t)
        m[-1, 1] = 0
        p = np.array([[0.01, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
        prop = np.stack([1 - p, p], -1)
        windows, _ = reference.sustained(t, y, m, prop, 2, dict(clip=10, min_arm=1, min_ess=1))
        np.testing.assert_allclose(windows[0][1], [12 / 16, 10 / 14])
        ipw = IPTWMSM(clip=10)
        ipw._compute_log_probs = lambda d: (np.zeros_like(p), np.log(p))
        batch = SimpleNamespace(T=torch.tensor(t), Y=torch.tensor(y), mask=torch.tensor(m))
        result = ipw.estimate_do(batch, t0=0, horizon=1, action=1, n_boot=1)
        self.assertEqual(result["arm_support"], 2)
        np.testing.assert_allclose(result["mu"], windows[0][1])
        self.assertTrue(np.isnan(result["ci_low"]).all())

    def test_both_steps_are_intervened_and_differentiable(self):
        for feedback in (False, True):
            actions = []
            coefficient = torch.tensor(0.0, requires_grad=True)

            def step(k, *, t_t, y_dyn, **kwargs):
                actions.append(t_t.tolist())
                return k, coefficient * t_t[:, None] + k

            model = SimpleNamespace(cfg=SimpleNamespace(use_y_in_dynamics=feedback), step=step)
            loss = window_loss(
                model,
                torch.zeros(2, 1),
                torch.ones(2, 2),
                torch.ones(2, 2),
                torch.zeros(2, 2, 1),
                torch.zeros(2, 2, 1),
                0,
                {2: [1.0, 1.0]},
            )
            self.assertTrue(len(actions) >= 2 and all(a == [2, 2] for a in actions))
            loss.backward()
            self.assertAlmostEqual(loss.item(), 0.5)
            self.assertAlmostEqual(coefficient.grad.item(), -0.5)

    def test_propensity_time_order(self):
        model = reference.Behaviour(1, 3, 2).eval()
        x = torch.zeros(3, 1)
        a = torch.zeros(3, 6, dtype=torch.long)
        t = a.clone()
        y = a.float()
        m = torch.ones_like(y)
        for lag in (1, 2, 6):
            original = model(x, a, t, y, m, lag)
            newy = y.clone()
            newy[:, max(0, 4 - lag) :] = 1
            newt = t.clone()
            newt[:, 3:] = 1
            altered = model(x, a, newt, newy, m, lag)
            torch.testing.assert_close(original[:, :4], altered[:, :4])

    def test_vae_hides_current_and_future_labels(self):
        model = SeqVAE(SeqVAEConfig(d_x=1)).eval()
        x = torch.zeros(5, 1)
        a = torch.zeros(5, 6, dtype=torch.long)
        y = torch.rand(5, 6)

        def predict(y):
            return model.predict_prefix(x=x, a=a, t=a, y=y, mask=torch.ones_like(y))["y_logits"]

        old = predict(y)
        for j in range(6):
            changed = y.clone()
            changed[:, j:] = 1 - changed[:, j:]
            torch.testing.assert_close(predict(changed)[:, : j + 1], old[:, : j + 1])

    def test_budget_and_feedback(self):
        y = np.random.default_rng(0).integers(2, size=(12, 20))
        for action in range(4):
            left = np.full(len(y), 10)
            errors = np.zeros(len(y), dtype=int)
            policy = simulation.Budget(action)
            for t in range(20):
                expected = irt.budget_action(action, t, errors, left)
                result = policy.act(
                    None,
                    t_index=t,
                    x=torch.zeros(len(y), 1),
                    a_t=None,
                    prev_y=torch.tensor(y[:, t - 1]),
                )
                np.testing.assert_array_equal(result.numpy(), expected)
                left -= expected
                errors = (errors + 1) * (y[:, t] == 0)
            self.assertTrue((left >= 0).all())

    def test_same_exogenous_paths_and_control(self):
        self.cfg.update(train=100, validation=20, test=30)
        d0, t0 = irt.generate(self.cfg, 711, 3, 0)
        d1, t1 = irt.generate(self.cfg, 711, 3, 2)
        d2, t2 = irt.generate(self.cfg, 711, 3, 2, True)
        np.testing.assert_array_equal(d0["A"], d1["A"])
        for key in ("fixed", "budget", "cost", "u"):
            np.testing.assert_array_equal(t0[key], t1[key])
        np.testing.assert_array_equal(d2["X"][:, -1], t1["u"])
        self.assertEqual(d1["X"].shape[1], 5)
        self.assertFalse(np.array_equal(d0["T"], d1["T"]))
        for key in ("T", "Y"):
            np.testing.assert_array_equal(d1[key], d2[key])
        np.testing.assert_allclose(t1["pulse"], t2["pulse"])

    def test_ablation_budget_and_schedule(self):
        for variant in ["full", *self.cfg["ablations"]]:
            k = fit.settings(self.cfg, "scm_causal", variant, 0.001, 3)
            self.assertEqual(sum(k[f"epochs_{j}"] for j in "abc"), 80)
            self.assertEqual(k["w_cf"], 0)
            self.assertEqual(k["do_actions"], [0, 1, 2])
        jobs = schedule(self.cfg)
        self.assertEqual(len(jobs), 26)
        self.assertEqual(len(jobs), len(set(jobs)))

    def test_value_regret_reselects_after_resampling(self):
        p = np.array([[0.9, 0.1], [0.1, 0.9]])
        m = scores.policy_metrics(p, np.array([[0.6, 0.8], [0.6, 0.8]]))
        np.testing.assert_allclose(m["regret"], [0.2, 0.0])
        np.testing.assert_array_equal(m["selected"], [0, 1])
