"""Student-disjoint fitting and common validation for sequence models."""

import contextlib
import hashlib
import json
import os
import random
import time

import numpy as np
import torch

from src import training
from src.baselines import load_base_model_from_checkpoint
from src.config import MODEL_KNOBS
from src.data import SequenceBatch

from .reference import chunks


def write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_text(
        json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(temp, path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensors(data, ids, device):
    return tuple(
        torch.as_tensor(
            data[k][ids], dtype=torch.long if k in ("A", "T") else torch.float32, device=device
        )
        for k in ("X", "A", "T", "Y", "M")
    )


class Batches:
    def __init__(self, data, device, seed, batch):
        self.values = tensors(data, data["train_idx"], device)
        self.n = len(self.values[0])
        self.batch = batch
        self.order = np.random.default_rng(seed)
        self.seed = seed * 1000000

    def __iter__(self):
        for ids in chunks(self.order.permutation(self.n), self.batch):
            self.seed += 1
            torch.manual_seed(self.seed)
            yield SequenceBatch(*(x[ids] for x in self.values))

    def __len__(self):
        return (self.n + self.batch - 1) // self.batch


def load(path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    wrapper = load_base_model_from_checkpoint(state, device=device)
    wrapper.model.eval()
    return wrapper


def settings(cfg, method, variant, lr, nt):
    k = dict(MODEL_KNOBS[method])
    k.update(lr=lr, lr_g=lr, lr_embed=lr, lr_gen=lr, save_checkpoints=False)
    if method == "scm_causal":
        a, b, c = cfg["stages"]
        k.update(
            epochs_a=a,
            epochs_b=b,
            epochs_c=c,
            paired_noise=True,
            w_cf=0.0,
            stage_snapshots=variant == "full",
            causal_every=1,
            do_actions=list(range(nt)),
        )
        if variant in ("no_align", "no_align_no_gan"):
            k["w_do"] = 0.0
        if variant in ("no_gan", "no_align_no_gan"):
            k["w_adv"] = 0.0
        if variant == "no_B":
            k.update(epochs_a=a + b, epochs_b=0)
        if variant in ("no_advT", "feedback_no_advT"):
            k["w_advT_causal"] = 0.0
        if variant in ("no_residual", "no_split"):
            k["w_t_pred_spurious"] = 0.0
        if variant == "no_split":
            k["k_c_ratio"] = 1.0
        if variant in ("feedback", "feedback_no_advT"):
            k["y_in_dynamics"] = True
    if cfg.get("smoke"):
        for key in k:
            if key.startswith("epochs") and k[key]:
                k[key] = 2 if variant == "no_B" and key == "epochs_a" else 1
    return k


def fit(data, cfg, method, variant, lr, seed, windows, out, device):
    done = out / "trained.json"
    if done.exists():
        info = json.loads(done.read_text())
        ckpt = out / info["checkpoint"]
        if digest(ckpt) != info["sha256"]:
            raise ValueError("Checkpoint hash differs from ledger")
        return ckpt
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    start = time.perf_counter()
    meta = dict(
        d_x=data["X"].shape[1],
        d_a=1,
        d_t=1,
        d_y=1,
        seq_len=data["A"].shape[1],
        a_is_discrete=True,
        t_is_discrete=True,
        a_vocab_size=int(data["A"].max() + 1),
        t_vocab_size=int(data["T"].max() + 1),
    )
    k = settings(cfg, method, variant, lr, meta["t_vocab_size"])
    write(
        out / "settings.json", dict(method=method, variant=variant, seed=seed, meta=meta, knobs=k)
    )
    if method == "scm_causal":
        k["reference_windows"] = windows
    kwargs = dict(
        meta=meta,
        knobs=k,
        out_dir=out,
        device=device,
        train_dl=Batches(data, device, seed, cfg["batch"]),
    )
    with (
        (out / "train.log").open("w", encoding="utf-8", buffering=1) as log,
        contextlib.redirect_stdout(log),
    ):
        if method in ("scm_causal", "rcgan"):
            path = training._train_adversarial_generator(method, **kwargs)
        else:
            path = getattr(training, "_train_" + method)(**kwargs)
    model = load(path, device).model
    if not all(torch.isfinite(v).all() for v in model.parameters()):
        raise FloatingPointError("Nonfinite model parameters")
    write(
        done,
        dict(
            checkpoint=path.name,
            sha256=digest(path),
            seconds=time.perf_counter() - start,
            parameters=sum(v.numel() for v in model.parameters()),
            steps=len(kwargs["train_dl"]),
        ),
    )
    return path


def select(data, cfg, method, windows, out, device):
    from .simulation import simulate

    seed = cfg["model_seeds"][0]
    records = []
    for i, lr in enumerate(cfg["lr_candidates"]):
        candidate = out / f"candidate{i}"
        path = fit(data, cfg, method, "full", lr, seed, windows, candidate, device)
        ids = data["val_idx"]
        pred, _ = simulate(load(path, device), data, ids, device, 4, 10100, causal=False)
        score = float(np.average((data["Y"][ids] - pred) ** 2, weights=data["M"][ids]))
        records.append(dict(lr=lr, brier=score, checkpoint=str(path.relative_to(out))))
    winner = min(records, key=lambda r: r["brier"])
    write(out / "selection.json", dict(candidates=records, winner=winner))
    return winner["lr"], out / winner["checkpoint"]
