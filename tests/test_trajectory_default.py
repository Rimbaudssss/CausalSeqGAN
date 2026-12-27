import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.model import CausalSeqGAN
from src.model.trajectory import CausalSeqGAN as Trajectory
from src.trajectory_cli import dataset, read_data
from src.trajectory_training import check, reload_gen


class StudentTrajectoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = CausalSeqGAN(dx=4, items=6, actions=3).eval()
        self.x = torch.randn(7, 4)
        self.a = torch.randint(6, (7, 30))
        self.t = torch.randint(3, (7, 30))
        self.y = torch.randint(2, (7, 30)).float()

    def test_default_checkpoint(self):
        self.assertIsInstance(self.model, Trajectory)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generator.pt"
            self.model.save(path)
            for restored in (CausalSeqGAN.load(path), reload_gen(path.parent, "cpu")):
                for k, w in self.model.state_dict().items():
                    torch.testing.assert_close(w, restored.state_dict()[k], rtol=0, atol=0)

    def test_filter_and_intervention(self):
        mask = torch.ones_like(self.y)
        errors = check(self.model, (self.x, self.a, self.t, self.y, mask))
        self.assertLess(max(errors.values()), 2.0e-5)
        u = torch.rand_like(self.y)
        reference = self.model.simulate(self.x, self.a, self.t, u)[0]
        observed = self.model.simulate(self.x, self.a, self.t, u, observational=True)[0]
        with torch.no_grad():
            self.model.hidden[1] = 2.0
        torch.testing.assert_close(reference, self.model.simulate(self.x, self.a, self.t, u)[0])
        self.assertFalse(
            torch.equal(
                observed, self.model.simulate(self.x, self.a, self.t, u, observational=True)[0]
            )
        )

    def test_policies_use_simulated_history(self):
        u = torch.rand_like(self.y)
        for j in range(4):
            pred, _, cost = self.model.simulate(self.x, self.a, self.t, u, policy=j)
            other = self.model.simulate(self.x, self.a, torch.zeros_like(self.t), u, policy=j)[0]
            torch.testing.assert_close(pred, other, rtol=0, atol=0)
            self.assertTrue((cost <= 10).all())
            if j < 2:
                self.assertTrue((cost == 10).all())

    def test_irt_from_packaged_config(self):
        data = dataset("multi_0_711", None, 30)
        self.assertEqual(data["T"].shape, (20000, 30))
        self.assertEqual(len(data["test_idx"]), 4000)
        np.testing.assert_array_equal(np.unique(data["T"]), [0, 1, 2])
        self.assertTrue({"pulse", "budget", "fixed", "u"}.isdisjoint(data))
        with self.assertRaises(ValueError):
            dataset("multi_0_711", None, 31)

    def test_split_preserves_students(self):
        n = 100
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.npz"
            np.savez(
                path,
                X=np.ones((n, 4)),
                A=np.zeros((n, 3)),
                T=np.tile([0, 1, 2], (n, 1)),
                Y=np.ones((n, 3)),
                learner_group=np.arange(n) // 2,
            )
            data = read_data(path, 3, 77)
            groups = [
                set(data["learner_group"][data[k + "_idx"]]) for k in ("train", "val", "test")
            ]
            self.assertEqual(sum(map(len, groups)), 50)
            self.assertEqual(len(set.union(*groups)), 50)
