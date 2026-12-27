"""Cross-fitted forecasts after one assignment at the index opportunity."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from src.config import CAUSALSEQGAN_ID, CAUSALSEQGAN_NAME, MODEL_KNOBS
from src.data import TrajectoryDataset
from src.model.baselines import load_rollout_model_from_checkpoint
from src.training import (
    _make_dataloader,
    _set_seed,
    _train_adversarial_generator,
    _train_crn,
    _train_timegan,
)

from .longitudinal_data import CONFIG, require

NETWORKS = {CAUSALSEQGAN_ID: CAUSALSEQGAN_NAME, "crn": "CRN", "timegan": "TimeGAN"}
DIRECT = ("Arm mean", "ANCOVA", "Sequential logistic g-computation")


def standardize(x, train):
    missing = ~np.isfinite(x)
    medians = np.array(
        [np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0 for col in x[train].T]
    )
    filled = np.where(missing, medians, x)
    mu, sd = filled[train].mean(0), filled[train].std(0)
    scaled = (filled - mu) / np.where(sd > 1e-8, sd, 1)
    return np.column_stack([scaled.clip(-8, 8), missing[:, missing[train].any(0)]])


def direct(p, x, test):
    """Enumerate all previous response histories for the logistic g-formula."""
    n, length = test.sum(), p.y.shape[1]
    predictions = np.empty((3, n, length, 2))
    for k in range(length):
        use = ~test & p.observed[:, k]
        z, y = p.arm[use], p.y[use, k]
        inputs = np.column_stack([np.ones(use.sum()), x[use], z])
        beta = np.linalg.lstsq(inputs, y, rcond=1e-10)[0]
        if np.unique(y).size == 1:
            logit = None
        else:
            logit = LogisticRegression(max_iter=1000).fit(
                np.column_stack([inputs[:, 1:], p.y[use, :k]]), y
            )
        if k == 0:
            histories = [{(): np.ones(n)}, {(): np.ones(n)}]
        for arm in (0, 1):
            predictors = np.column_stack([x[test], np.full(n, arm)])
            predictions[0, :, k, arm] = y[z == arm].mean()
            predictions[1, :, k, arm] = np.column_stack([np.ones(n), predictors]) @ beta
            branches = {}
            for path, mass in histories[arm].items():
                design = np.column_stack([predictors, np.tile(path, (n, 1))])
                prob = logit.predict_proba(design)[:, 1] if logit else np.full(n, y[0])
                branches[path + (1,)] = mass * prob
                branches[path + (0,)] = mass * (1 - prob)
            histories[arm] = branches
            predictions[2, :, k, arm] = sum(mass for path, mass in branches.items() if path[-1])
    return predictions


def pulse(z, length):
    t = np.full((len(z), length), 2, dtype=np.int64)
    t[:, 0] = z
    return t


def pooled(panels, folds, fold):
    length = max(p.y.shape[1] for p in panels)

    def pad(a):
        return np.pad(a, ((0, 0), (0, length - a.shape[1])))

    test = np.concatenate(folds) == fold
    x = standardize(np.vstack([p.x for p in panels]), ~test)
    participant = np.concatenate([p.subject for p in panels])
    require(not np.intersect1d(participant[test], participant[~test]).size, "Student leakage")
    rank = np.vstack(
        [np.tile(np.arange(length) + i * length, (len(p.y), 1)) for i, p in enumerate(panels)]
    )
    assign = pulse(np.concatenate([p.arm for p in panels]), length)
    outcomes = np.vstack([pad(p.y) for p in panels])
    observed = np.vstack([pad(p.observed) for p in panels])
    ds = TrajectoryDataset(
        X=torch.tensor(x[~test], dtype=torch.float32),
        A=torch.tensor(rank[~test], dtype=torch.long),
        T=torch.tensor(assign[~test], dtype=torch.long),
        Y=torch.tensor(outcomes[~test], dtype=torch.float32),
        mask=torch.tensor(observed[~test], dtype=torch.float32),
    )
    meta = dict(
        d_x=x.shape[1],
        a_is_discrete=True,
        a_vocab_size=len(panels) * length,
        d_a=1,
        t_is_discrete=True,
        t_vocab_size=3,
        d_t=1,
        d_y=1,
        seq_len=length,
    )
    return ds, meta, x[test], rank[test]


def hyperparameters(model, smoke):
    k = dict(MODEL_KNOBS[model], save_checkpoints=False, log_every=10000)
    if model == CAUSALSEQGAN_ID:
        k.update(
            dynamics="gru",
            d_k=64,
            k_c_ratio=0.5,
            w_cf=0.0,
            w_do=0.0,
            w_advT_causal=0.0,
            w_t_pred_spurious=0.0,
            disc_input="sampled",
            y_in_dynamics=False,
        )
    if model == "crn":
        k.update(crn_w_treat=0.0)
    if smoke:
        k.update({name: 1 for name in k if name.startswith("epochs")})
    return k


@torch.no_grad()
def forecasts(model, name, test_x, rank, device, seed, draws):
    model.eval()
    batches = []
    for i in range(0, len(test_x), 1024):
        x = torch.tensor(test_x[i : i + 1024], dtype=torch.float32, device=device)
        a = torch.tensor(rank[i : i + 1024], dtype=torch.long, device=device)
        preds = []
        for arm in (0, 1):
            torch.manual_seed(8191 * seed + i)
            t = torch.full_like(a, 2)
            t[:, 0] = arm
            total = torch.zeros_like(t, dtype=torch.float32)
            for _ in range(draws):
                ro = model.rollout(x=x, a=a, t_obs=t, stochastic_y=name == "crn")
                total += ro["y_logits"].sigmoid().squeeze(-1)
            preds.append((total / draws).cpu().numpy())
        batches.append(np.stack(preds, axis=-1))
    return np.concatenate(batches)


def neural(batch, name, device, seed, smoke):
    _set_seed(seed)
    train, meta, x, rank = batch
    loader = _make_dataloader(train, batch_size=CONFIG["batch"], shuffle=True, drop_last=False)
    with tempfile.TemporaryDirectory(prefix="longitudinal_") as directory:
        kwargs = dict(
            train_dl=loader,
            meta=meta,
            device=device,
            out_dir=Path(directory),
            knobs=hyperparameters(name, smoke),
        )
        if name == CAUSALSEQGAN_ID:
            path = _train_adversarial_generator(name, **kwargs)
        else:
            path = {"timegan": _train_timegan, "crn": _train_crn}[name](**kwargs)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model, _ = load_rollout_model_from_checkpoint(ckpt, device=device)
    params = sum(p.numel() for p in model.parameters())
    return forecasts(model, name, x, rank, device, seed, 2 if smoke else CONFIG["draws"]), params


def crossfit(panels, device, smoke, runtimes, endpoint):
    seeds = CONFIG["model_seeds"][:1] if smoke else CONFIG["model_seeds"]
    methods = dict.fromkeys(DIRECT, [None]) | dict.fromkeys(NETWORKS.values(), seeds)
    predictions = {
        p.name: {m: np.full((len(s), *p.y.shape, 2), np.nan) for m, s in methods.items()}
        for p in panels
    }
    folds = [p.folds for p in panels]
    for fold in range(3):
        start = time.monotonic()
        for p, f in zip(panels, folds):
            test = f == fold
            direct_fit = direct(p, standardize(p.x, ~test), test)
            for m, y in zip(DIRECT, direct_fit):
                predictions[p.name][m][0, test] = y
        runtimes.append(
            dict(
                endpoint=endpoint,
                fold=fold,
                method="Direct total",
                seconds=time.monotonic() - start,
            )
        )
        batch = pooled(panels, folds, fold)
        for model, name in NETWORKS.items():
            for j, seed in enumerate(seeds):
                start = time.monotonic()
                print(f"[{endpoint}] fold={fold} {name} seed={seed}", flush=True)
                y, params = neural(batch, model, device, seed, smoke)
                runtimes.append(
                    dict(
                        endpoint=endpoint,
                        fold=fold,
                        method=name,
                        seed=seed,
                        params=params,
                        seconds=time.monotonic() - start,
                    )
                )
                offset = 0
                for p, f in zip(panels, folds):
                    idx = f == fold
                    predictions[p.name][name][j, idx] = y[
                        offset : offset + idx.sum(), : p.y.shape[1]
                    ]
                    offset += idx.sum()
                require(offset == len(y), "Missing held-out predictions")
    for trial in predictions.values():
        require(all(np.isfinite(y).all() for y in trial.values()), "Non-finite forecast")
    return predictions
