"""Match the original baseline selection budget using the trajectory likelihood model."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.trajectory_training import batch, fit, predict, reload_gen, save, simulate

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/final_20261227"
BENCHMARK = ROOT / "results/revision/run_20261225_175257"
SEEDS = (42, 43, 44)
RATES = (0.025, 0.0125)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature():
    return {
        name: digest(ROOT / name)
        for name in (
            "src/model/trajectory.py",
            "src/trajectory_training.py",
            "scripts/final_run/common.py",
            "scripts/revision/irt.py",
            "configs/revision.json",
        )
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lock(path, spec):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if read(path) != spec:
            raise ValueError(f"Protocol or input changed at {path}")
    else:
        save(path, spec)


def check_data(data):
    ids = [data[k + "_idx"] for k in ("train", "val", "test")]
    groups = [set(data["learner_group"][x]) for x in ids]
    assert sum(map(len, groups)) == len(set.union(*groups))
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(len(data["X"])))
    assert all(len(i) > 0 for i in ids)
    assert data["A"].shape == data["Y"].shape == data["T"].shape == data["M"].shape
    assert np.isin(data["Y"][data["M"] > 0], [0, 1]).all()
    assert np.all(np.diff(data["M"].astype(float), axis=1) <= 0)
    assert np.isfinite(data["X"]).all()
    for k in ("A", "T"):
        assert np.min(data[k]) >= 0 and data[k].max() == data[k][ids[0]].max()
    return {
        k: hashlib.sha256(data[k].tobytes()).hexdigest()
        for k in ("X", "A", "T", "Y", "M", "train_idx", "val_idx", "test_idx", "learner_group")
    }


def trained(data, target, lr, seed, device, epochs):
    seal = target / "trained.json"
    if seal.is_file():
        rec = read(seal)
        assert rec["lr"] == lr and rec["seed"] == seed and rec["epochs"] == epochs
        assert all(digest(target / key) == v for key, v in rec["sha"].items())
    else:
        fit(data, seed, target, device, epochs=epochs, lr=lr, last_epoch=True)
        assert read(target / "fit.json")["chosen"] == epochs
        save(
            seal,
            dict(
                lr=lr,
                seed=seed,
                epochs=epochs,
                sha={key: digest(target / key) for key in ("generator.pt", "fit.json")},
            ),
        )
    return reload_gen(target, device)


def fit_predict(data, out, device, *, smoke=False, full=False):
    """Only recorded data is accepted. Validation uses simulated response histories."""
    out = Path(out)
    epochs, draws = (2, 4) if smoke else (32, 20)
    lock(
        out / "settings.json",
        dict(
            files=signature(),
            data=check_data(data),
            epochs=epochs,
            draws=draws,
            full=full,
            seeds=list(SEEDS),
            rates=list(RATES),
            selection="validation path Brier, seed 42, 4 draws, last epoch",
        ),
    )
    torch.set_float32_matmul_precision("highest")
    scores = []
    for j, lr in enumerate(RATES):
        net = trained(data, out / f"candidate{j}", lr, SEEDS[0], device, epochs)
        x, a, t, y, m = batch(data, "val", device)
        preds = simulate(net, x, a, t, 4, 10100, obs=True)[0]
        score = float(np.average((y.cpu().numpy() - preds) ** 2, weights=m.cpu().numpy()))
        assert np.isfinite(score)
        scores.append(score)
        del net
    selected = int(np.argmin(scores))
    lock(out / "selection.json", dict(brier=scores, selected=selected, lr=RATES[selected]))
    index = hashlib.sha256(data["test_idx"].astype("<i8").tobytes()).hexdigest()
    outputs = {}
    for seed in SEEDS:
        dest = out / str(seed)
        dest.mkdir(exist_ok=True)
        ckpt = out / f"candidate{selected}" if seed == SEEDS[0] else dest
        net = trained(data, ckpt, RATES[selected], seed, device, epochs)
        predfile = dest / "estimates.npz"
        done = dest / "complete.json"
        if not done.is_file():
            if full:
                res = predict(net, data, draws, coupled=False)
            else:
                x, a, t = [
                    torch.as_tensor(
                        data[k][data["test_idx"]],
                        device=device,
                        dtype=torch.float32 if k == "X" else torch.long,
                    )
                    for k in ("X", "A", "T")
                ]
                pairs = [simulate(net, x, a, t, draws, 23017, policy=j) for j in range(4)]
                res = {
                    "budget": np.stack([p for p, _ in pairs], axis=1),
                    "cost": np.stack([c for _, c in pairs], axis=1),
                }
            assert all(np.isfinite(v).all() for v in res.values())
            np.savez(predfile, **res)
            save(
                done,
                dict(
                    estimates_sha256=digest(predfile),
                    test_idx_sha256=index,
                    seed=seed,
                    weights=digest(ckpt / "generator.pt"),
                    selection=digest(out / "selection.json"),
                ),
            )
        manifest = read(done)
        assert manifest["estimates_sha256"] == digest(predfile)
        assert manifest["test_idx_sha256"] == index and manifest["weights"] == digest(
            ckpt / "generator.pt"
        )
        assert manifest["selection"] == digest(out / "selection.json")
        with np.load(predfile, allow_pickle=False) as z:
            outputs[seed] = dict(z)
        del net
    return outputs
