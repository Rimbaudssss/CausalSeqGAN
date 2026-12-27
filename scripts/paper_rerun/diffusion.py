"""Forward-only diffusion baseline for the paper's sequence benchmarks."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.revision import fit, scores, simulation, utility
from src.baselines import wrap_torch_model
from src.model.baselines import SeqDiffusion, SeqDiffusionConfig


class _ForwardBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.ln1, self.attn = block.ln1, block.attn
        self.ln2, self.ffn = block.ln2, block.ffn

    def forward(self, x, *, key_padding_mask):
        length = x.size(1)
        future = torch.ones((length, length), dtype=torch.bool, device=x.device).triu(1)
        h = self.ln1(x)
        update, _ = self.attn(
            h, h, h, attn_mask=future, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = x + update
        return x + self.ffn(self.ln2(x))


class ForwardDiffusion(SeqDiffusion):
    """Keep the original initialization and prohibit future keys at every denoising step."""

    def __init__(self, cfg):
        if cfg.backbone != "transformer" or cfg.n_layers < 1:
            raise ValueError("Forward diffusion requires Transformer blocks")
        super().__init__(cfg)
        self.blocks = nn.ModuleList(_ForwardBlock(block) for block in self.blocks)


def _config(data, knobs):
    return SeqDiffusionConfig(
        d_x=data["X"].shape[1],
        d_a=1,
        d_t=1,
        a_vocab_size=int(data["A"].max() + 1),
        t_vocab_size=int(data["T"].max() + 1),
        num_steps=knobs["diff_steps"],
        backbone=knobs["diff_backbone"],
        beta_start=knobs.get("diff_beta_start", 1e-4),
        beta_end=knobs.get("diff_beta_end", 0.02),
        time_emb_dim=knobs.get("diff_time_emb_dim", 64),
        model_dim=knobs.get("diff_model_dim", 128),
        n_layers=knobs.get("diff_n_layers", 2),
        n_heads=knobs.get("diff_n_heads", 4),
        dropout=knobs.get("dropout", 0.1),
        a_emb_dim=knobs.get("a_emb_dim", 32),
        t_emb_dim=knobs.get("t_emb_dim", 16),
    )


def _checkpoint(folder):
    trained = json.loads((folder / "trained.json").read_text(encoding="utf-8"))
    path = folder / trained["checkpoint"]
    if not trained.get("masked") or fit.digest(path) != trained["sha256"]:
        raise ValueError("Invalid forward diffusion checkpoint or digest")
    return path


def _read(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("model") != "forward_diffusion" or state.get("masked") is not True:
        raise ValueError("Refusing to load a checkpoint without causal attention")
    model = ForwardDiffusion(SeqDiffusionConfig(**state["model_cfg"]))
    model.load_state_dict(state["model_state"], strict=True)
    return wrap_torch_model(model.to(device).eval(), name="diffusion")


def load(out, seed, device):
    return _read(_checkpoint(Path(out) / str(seed)), device)


@torch.no_grad()
def check_prefix(model, data, device):
    """Couple training dropout and all sampler noise while changing the suffix."""
    ids = data["train_idx"][:16]
    x, a, t, _, m = fit.tensors(data, ids, device)
    length = a.shape[1]
    if length < 2:
        raise ValueError("Need at least two positions to test the attention mask")
    cut = max(1, length // 2)
    # Probe both visible and hidden future tokens, even in short padded episodes.
    m = torch.ones_like(m)
    aa, tt, mm = a.clone(), t.clone(), m.clone()
    aa[:, cut:] = (aa[:, cut:] + 1) % model.cfg.a_vocab_size
    tt[:, cut:] = (tt[:, cut:] + 1) % model.cfg.t_vocab_size
    mm[:, cut:] = 0
    noisy = torch.linspace(-1.0, 1.0, a.numel(), device=device).reshape(*a.shape, 1)
    altered = noisy.clone()
    altered[:, cut:] += 1.0
    times = torch.full((len(ids),), model.cfg.num_steps // 2, dtype=torch.long, device=device)
    checks = {"observed_prefix": cut, "layers": len(model.blocks)}
    training = model.training
    try:
        for mode in ("train", "eval", "sample"):
            model.train(mode == "train")

            def compute(context, action, mask, y):
                torch.manual_seed(90131)
                if mode == "sample":
                    result = model.sample(x=x, a=context, t=action, mask=mask)
                else:
                    result = model._predict_eps(
                        x=x, a=context, t=action, mask=mask, y_noisy=y, timesteps=times
                    )
                return result[:, :cut]

            baseline = compute(a, t, m, noisy)
            changed = compute(aa, tt, m, altered)
            padded = compute(a, t, mm, noisy)
            for kind, test in (("tokens", changed), ("mask", padded)):
                torch.testing.assert_close(baseline, test, rtol=1e-5, atol=1e-6)
                checks[f"{mode}_{kind}_max_abs"] = float((baseline - test).abs().max())
    finally:
        model.train(training)
    return checks


def _train(data, cfg, device, folder, seed, lr):
    if (folder / "trained.json").exists():
        return _checkpoint(folder)
    start = time.perf_counter()
    knobs = fit.settings(cfg, "diffusion", "full", lr, int(data["T"].max() + 1))
    config = _config(data, knobs)
    fit.write(
        folder / "settings.json",
        dict(method="diffusion", masked=True, seed=seed, knobs=knobs, model_cfg=asdict(config)),
    )
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    batches = fit.Batches(data, device, seed, cfg["batch"])
    model = ForwardDiffusion(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    epochs = knobs["epochs"]
    with (folder / "train.log").open("w", encoding="utf-8", buffering=1) as log:
        for epoch in range(1, epochs + 1):
            total = 0.0
            for batch in batches:
                loss = model.denoising_loss(
                    x=batch.X, a=batch.A, t=batch.T, y=batch.Y, mask=batch.mask
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item()
            if not np.isfinite(total):
                raise FloatingPointError("Nonfinite diffusion training loss")
            print(f"epoch={epoch} loss={total / len(batches):.8f}", file=log)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Nonfinite diffusion parameters")
    elapsed = time.perf_counter() - start
    checks = check_prefix(model, data, device)
    path = folder / f"ckpt_diffusion_ep{epochs}.pt"
    tmp = path.with_suffix(".part")
    torch.save(
        dict(
            model="forward_diffusion",
            masked=True,
            epoch=epochs,
            model_cfg=asdict(config),
            model_state=model.state_dict(),
        ),
        tmp,
    )
    tmp.replace(path)
    fit.write(
        folder / "trained.json",
        dict(
            masked=True,
            checkpoint=path.name,
            sha256=fit.digest(path),
            seed=seed,
            lr=lr,
            seconds=elapsed,
            parameters=sum(p.numel() for p in model.parameters()),
            steps=len(batches),
            epochs=epochs,
            prefix=checks,
        ),
    )
    return path


def _select(data, cfg, device, out):
    seed = cfg["model_seeds"][0]
    ledger = out / "selection.json"
    if ledger.exists():
        winner = json.loads(ledger.read_text(encoding="utf-8"))["winner"]
        _checkpoint(out / winner["folder"])
        return winner
    records = []
    idx = data["val_idx"]
    for j, lr in enumerate(cfg["lr_candidates"]):
        folder = out / f"candidate{j}"
        ckpt = _train(data, cfg, device, folder, seed, lr)
        pred, _ = simulation.simulate(
            _read(ckpt, device), data, idx, device, 4, 10100, causal=False
        )
        score = float(np.average((data["Y"][idx] - pred) ** 2, weights=data["M"][idx]))
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation score")
        records.append(
            dict(lr=lr, brier=score, folder=folder.name, checkpoint=str(ckpt.relative_to(out)))
        )
    winner = min(records, key=lambda r: r["brier"])
    fit.write(ledger, dict(candidates=records, winner=winner))
    return winner


def _assess(data, truth, cfg, device, out, seed):
    folder = out / str(seed)
    stamp = folder / "complete.json"
    path = _checkpoint(folder)
    digest = fit.digest(path)
    if stamp.exists():
        done = json.loads(stamp.read_text(encoding="utf-8"))
        if done["sha256"] != digest:
            raise ValueError("Assessment and selected weights disagree")
        if all(
            (folder / key).is_file() and fit.digest(folder / key) == sha
            for key, sha in done["outputs"].items()
        ):
            return
    start = time.perf_counter()
    wrapper = load(out, seed, device)
    checks = check_prefix(wrapper.model, data, device)
    outputs = []
    if truth is not None:
        # Shared full paths keep identical random streams at each shorter horizon.
        estimates = simulation.oracle_predictions(wrapper, data, {**cfg, "horizons": []}, device)
        if set(estimates) != {"pulse", "fixed"}:
            raise ValueError("Diffusion is ineligible for closed-loop evaluation")
        np.savez(folder / "estimates.npz", **estimates)
        scores.score(estimates, truth, cfg, folder)
        outputs.extend(["estimates.npz", "effects.csv", "curves.csv", "policies.csv"])
    elapsed = time.perf_counter() - start
    if data["name"] in [*cfg["obs"], "dkt"]:
        fake, _ = simulation.simulate(
            wrapper, data, data["train_idx"], device, 1, 12031, causal=False, sample=True
        )
        utility.evaluate(data, fake, None, folder, seed, cfg["student_bootstrap"])
        outputs.extend(["utility.json", "calibration.csv"])
        if data["name"] == "dkt":
            outputs.append("privacy.json")
    fit.write(
        stamp,
        dict(
            checkpoint=str(path),
            sha256=digest,
            masked=True,
            prefix=checks,
            eval_seconds=time.perf_counter() - start,
            rollout_seconds=elapsed,
            outputs={name: fit.digest(folder / name) for name in outputs},
        ),
    )


def _signature(data, truth, cfg):
    h = hashlib.sha256()
    for source in (data, truth or {}):
        for key, value in sorted(source.items()):
            if isinstance(value, np.ndarray):
                h.update(str((key, value.shape, value.dtype)).encode())
                h.update(np.ascontiguousarray(value).view(np.uint8))
    return dict(
        dataset=data["name"],
        inputs_sha256=h.hexdigest(),
        masked=True,
        configuration=cfg,
        source_sha256=fit.digest(Path(__file__)),
    )


def run(data, truth, cfg, device, out):
    out = Path(out)
    device = torch.device(device)
    signature = _signature(data, truth, cfg)
    ledger = out / "diffusion.json"
    if ledger.exists():
        if json.loads(ledger.read_text(encoding="utf-8")) != signature:
            raise ValueError("Inputs or protocol changed. Use a fresh diffusion directory.")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("A separate output directory is required for masked diffusion")
    else:
        fit.write(ledger, signature)
    validation = out / "validation"
    winner = _select(data, cfg, device, validation)
    for i, seed in enumerate(cfg["model_seeds"]):
        folder = out / str(seed)
        if i == 0:
            source = validation / winner["folder"]
            path = _checkpoint(source)
            info = json.loads((source / "trained.json").read_text(encoding="utf-8"))
            info.update(
                checkpoint=str(Path("..") / path.relative_to(out)), reused_validation_fit=True
            )
            fit.write(folder / "trained.json", info)
        else:
            _train(data, cfg, device, folder, seed, winner["lr"])
        _assess(data, truth, cfg, device, out, seed)
        print(data["name"], "diffusion", seed, "complete", flush=True)
