import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.paper_rerun import diffusion
from scripts.revision import irt, simulation
from src.model.baselines import SeqDiffusion, SeqDiffusionConfig


def example(actions=3):
    cfg = dict(
        train=18,
        validation=6,
        test=8,
        split_seed=20261225,
        steps=5,
        t0=[0, 2],
        horizons=[1, 3, 5],
        budget_window=5,
        action_budget=10,
        model_seeds=[42, 43],
        lr_candidates=[0.001, 0.0005],
        batch=16,
        draws=1,
        student_bootstrap=8,
        obs=["assist09", "oulad", "statics"],
        smoke=True,
    )
    data, truth = irt.generate(cfg, 711, actions, 0)
    data["name"] = "multi_0_711" if actions == 3 else "binary_0_711"
    return data, truth, cfg


class ForwardDiffusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_order_and_gradient(self):
        conf = SeqDiffusionConfig(
            d_x=2,
            num_steps=3,
            backbone="transformer",
            model_dim=16,
            a_vocab_size=4,
            t_vocab_size=3,
            n_layers=3,
        )
        torch.manual_seed(110)
        model = diffusion.ForwardDiffusion(conf).eval()
        torch.manual_seed(110)
        original = SeqDiffusion(conf)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(model.state_dict()[key], value)
        x = torch.randn(8, 2)
        a = torch.randint(0, 4, (8, 6))
        t = torch.randint(0, 3, (8, 6))
        m = torch.ones_like(a, dtype=torch.float32)
        y = torch.randn(8, 6, 1, requires_grad=True)
        times = torch.zeros(8, dtype=torch.long)
        eps = model._predict_eps(x=x, a=a, t=t, mask=m, y_noisy=y, timesteps=times)
        grad = torch.autograd.grad(eps[:, 2].sum(), y)[0]
        self.assertEqual(float(grad[:, 3:].abs().max()), 0)
        self.assertGreater(float(grad[:, :3].abs().max()), 0)
        for cut in (1, 3, 5):

            def sample(aa, tt, mm):
                torch.manual_seed(115)
                return model.rollout(x=x, a=aa, t_obs=tt, mask=mm)["y"][:, :cut]

            ref = sample(a, t, m)
            for key in range(3):
                aa, tt, mm = a.clone(), t.clone(), m.clone()
                if key == 0:
                    aa[:, cut:] = (aa[:, cut:] + 1) % 4
                elif key == 1:
                    tt[:, cut:] = (tt[:, cut:] + 1) % 3
                else:
                    mm[:, cut:] = 0
                torch.testing.assert_close(ref, sample(aa, tt, mm))

    def test_three_actions_and_resume(self):
        data, truth, cfg = example()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            diffusion.run(data, truth, cfg, "cpu", root)
            winner = json.loads((root / "validation" / "selection.json").read_text())
            self.assertEqual(len(winner["candidates"]), 2)
            self.assertEqual(len(list(root.rglob("*.pt"))), 3)
            for seed in ("42", "43"):
                path = root / seed
                marker = json.loads((path / "complete.json").read_text())
                self.assertTrue(marker["masked"])
                self.assertEqual(marker["prefix"]["sample_mask_max_abs"], 0)
                with np.load(path / "estimates.npz") as z:
                    self.assertEqual(set(z.files), {"pulse", "fixed"})
                    self.assertEqual(z["pulse"].shape, truth["pulse"].shape)
                    np.testing.assert_allclose(z["fixed"][:, 0], z["fixed"][:, 3])
                    np.testing.assert_allclose(z["fixed"][:, 1], z["fixed"][:, 2])
                self.assertNotIn("budget", pd.read_csv(path / "policies.csv").kind.values)
            wrapper = diffusion.load(root, 42, "cpu")
            self.assertEqual(wrapper.name, "diffusion")
            self.assertIsInstance(wrapper.model, diffusion.ForwardDiffusion)
            with self.assertRaises(ValueError):
                simulation.simulate(wrapper, data, data["test_idx"], "cpu", 1, 12, policy=2)
            checkpoint = diffusion._checkpoint(root / "42")
            original = checkpoint.stat().st_mtime_ns
            (root / "42" / "effects.csv").unlink()
            diffusion.run(data, truth, cfg, "cpu", root)
            self.assertTrue((root / "42" / "effects.csv").exists())
            self.assertEqual(checkpoint.stat().st_mtime_ns, original)
            with self.assertRaisesRegex(ValueError, "protocol changed"):
                diffusion.run(data, truth, {**cfg, "draws": 2}, "cpu", root)

    def test_conditional_utility_and_checkpoint_guard(self):
        data, _, cfg = example(actions=2)
        cfg["model_seeds"] = [42]
        data["name"] = "assist09"
        data["M"][::2, -2:] = 0
        data["M"][::3, 1:] = 0
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            diffusion.run(data, None, cfg, "cpu", root)
            stats = json.loads((root / "42" / "utility.json").read_text())
            self.assertIsNone(stats["factual_auc"])
            self.assertTrue(np.isfinite(stats["tstr_brier"]))
            self.assertFalse((root / "42" / "estimates.npz").exists())
            path = diffusion._checkpoint(root / "42")
            invalid = torch.load(path, weights_only=True)
            invalid["masked"] = False
            torch.save(invalid, path)
            with self.assertRaisesRegex(ValueError, "causal attention"):
                diffusion._read(path, "cpu")
            with self.assertRaisesRegex(ValueError, "digest"):
                diffusion.load(root, 42, "cpu")
