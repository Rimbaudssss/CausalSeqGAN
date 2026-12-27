"""Consistency tests for final tables and source separation."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.paper_rerun.replay import paper_summaries
from scripts.revision.run import sources


class PaperReplication(unittest.TestCase):
    def test_supplement_is_outside_parent(self):
        self.assertFalse(any("paper_rerun" in k for k in sources()))

    def test_summary_cells(self):
        cfg = json.loads(Path("configs/revision.json").read_text())
        effects, policies, utility, stages, privacy = [], [], [], [], []
        for seed in cfg["model_seeds"]:
            for method in cfg["methods"] + cfg["ablations"]:
                cell = dict(dataset="dkt", method=method, training_seed=seed)
                utility.append(
                    {
                        **cell,
                        **{
                            f"{k}_{m}": 0.7
                            for k in ("trtr", "tstr", "factual")
                            for m in ("auc", "brier", "ece")
                        },
                    }
                )
                for k in cfg["horizons"]:
                    effects.append(dict(**cell, t0=0, action=1, K=k, pehe=0.2, ate_error=0.3))
                    policies.append(
                        dict(**cell, K=k, policy="never", kind="fixed", value_mae=0.5, regret=0.0)
                    )
                privacy.append(
                    {
                        **cell,
                        "attack_auc": 0.5,
                        "attack_balanced_acc": 0.5,
                        "answer_match.generated": 0.0,
                        "answer_match.heldout": 0.0,
                        "summary_match.generated": 0.1,
                        "summary_match.heldout": 0.1,
                    }
                )
            for stage in ("A", "B", "C"):
                stages.append(
                    dict(
                        stage=stage,
                        seed=seed,
                        pehe=0.2,
                        ate_error=0.3,
                        value_mae=0.5,
                        regret=0.0,
                        factual_auc=0.7,
                    )
                )
        frames = {
            k: [pd.DataFrame(rows)]
            for k, rows in dict(
                effects=effects, policies=policies, utility=utility, privacy=privacy
            ).items()
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "tables").mkdir()
            (out / "stages").mkdir()
            pd.DataFrame(stages).to_csv(out / "stages" / "stage_seeds.csv", index=False)
            paper_summaries(out, frames, cfg)
            self.assertEqual(len(pd.read_csv(out / "tables" / "dkt_components.csv")), 12)
            self.assertEqual(len(pd.read_csv(out / "tables" / "dkt_horizons.csv")), 30)
            frames["effects"][0] = frames["effects"][0].iloc[1:]
            with self.assertRaises(ValueError):
                paper_summaries(out, frames, cfg)
