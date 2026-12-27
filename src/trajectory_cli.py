"""Train the student trajectory model and save held-out forecasts."""

import argparse
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch

from scripts.final_run.common import BENCHMARK, check_data, digest

from .trajectory_training import batch, fit, predict, reload_gen, save, simulate


def read_data(path, steps, split_seed):
    with np.load(path, allow_pickle=False) as z:
        arrays = {
            k: z[k]
            for k in ("X", "A", "T", "Y", "M", "learner_group", "train_idx", "val_idx", "test_idx")
            if k in z
        }
    n = len(arrays["X"])
    arrays.setdefault("M", np.ones(arrays["T"].shape[:2], dtype="f"))
    arrays.setdefault("learner_group", np.arange(n))
    arrays["X"] = arrays["X"].astype("f")
    for key in ("A", "T", "Y", "M"):
        v = arrays[key][:, :steps]
        if v.ndim == 3 and v.shape[-1] == 1:
            v = v[:, :, 0]
        if v.ndim != 2 or not np.isfinite(v).all():
            raise ValueError(f"{key} must be a finite sequence of scalars")
        if key in ("A", "T") and not np.equal(v, np.floor(v)).all():
            raise ValueError(f"Expected integer codes for {key}")
        arrays[key] = v.astype("int64" if key in ("A", "T") else "f")
    if not np.isin(arrays["M"], [0, 1]).all() or np.any(arrays["M"].sum(1) == 0):
        raise ValueError("Provide a nonempty prefix mask per student")
    keys = ("train_idx", "val_idx", "test_idx")
    if not any(k in arrays for k in keys):
        groups = arrays["learner_group"]
        order = np.random.default_rng(split_seed).permutation(np.unique(groups))
        if len(order) < 10:
            raise ValueError("Supply explicit splits when there are fewer than ten students")
        chunks = np.split(order, [7 * len(order) // 10, 8 * len(order) // 10])
        for k, chunk in zip(keys, chunks):
            arrays[k] = (
                chunk
                if np.array_equal(groups, np.arange(n))
                else np.flatnonzero(np.isin(groups, chunk))
            )
    if not all(k in arrays for k in keys):
        raise ValueError("All three index arrays are required when supplying splits")
    if not np.isin(arrays["Y"], [0, 1]).all() or arrays["T"].max() not in (1, 2):
        raise ValueError("Use binary responses, zero padding and two or three action levels")
    check_data(arrays)
    return arrays


def dataset(name, custom, steps):
    if custom is not None:
        return read_data(custom, steps, 20261225)
    if name in ("dkt", "irt_synth", "dkt_synth"):
        return read_data("data/dkt_synth.npz", steps, 20261225)
    if name in ("assist09", "statics", "oulad"):
        return read_data(BENCHMARK / "observations" / (name + ".npz"), steps, 20261225)
    from scripts.revision import irt

    cfg = json.loads(files("configs").joinpath("revision.json").read_text(encoding="utf-8"))
    environment, _, seed = name.rpartition("_")
    valid = {"binary_0", "visible_2", *(f"multi_{b}" for b in cfg["confounding"])}
    if (
        environment not in valid
        or seed not in {str(s) for s in cfg["data_seeds"]}
        or steps != cfg["steps"]
    ):
        raise ValueError(f"Unrecognized dataset or length {name}/{steps}")
    mode, strength = environment.split("_")
    data, _ = irt.generate(
        cfg, int(seed), 2 if mode == "binary" else 3, float(strength), mode == "visible"
    )
    return data


@torch.no_grad()
def test_predictions(model, data, name, draws):
    x, a, t, y, m = batch(data, "test", model.grid.device)
    if name == "oulad":
        pred = simulate(model, x, a, t, draws, 8000, obs=True)[0]
    else:
        pred = (
            torch.cat(
                [model(*parts)[1] for parts in zip(*[v.split(2048) for v in (x, a, t, y, m)])]
            )
            .cpu()
            .numpy()
        )
    return pred, float(np.average((pred - y.cpu().numpy()) ** 2, weights=m.cpu().numpy()))


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use rct for the participant-disjoint trial benchmark, or reference for archived checkpoint workflows.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--datasets", help="dkt, multi_0_711, assist09, statics or oulad")
    group.add_argument("--data-npz", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--out_root", type=Path, default=Path("checkpoints/trajectories"))
    parser.add_argument("--checkpoint", type=Path, help="Folder containing a fitted generator.pt")
    parser.add_argument("--models", "--baseline", type=str, default="CausalSeqGAN")
    args = parser.parse_args(argv)
    if args.models.casefold() not in ("causalseqgan", "scm_causal"):
        parser.error("Use the reference command for baseline suites")
    if min(args.batch_size, args.draws, args.epochs, args.seq_len) <= 0:
        parser.error("Sizes must be positive")
    device = (
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    names = ["custom"] if args.data_npz else (args.datasets or "dkt").split(",")
    if args.checkpoint and len(names) != 1:
        parser.error("Choose one dataset for a single checkpoint")
    for name in names:
        data = dataset(name, args.data_npz, args.seq_len)
        dest = args.out_root / name / str(args.seed)
        if dest.exists() and any(dest.iterdir()):
            parser.error(f"Choose a new --out_root to preserve files in {dest}")
        dest.mkdir(exist_ok=True, parents=True)
        if args.checkpoint:
            net = reload_gen(args.checkpoint, device)
        else:
            net = fit(data, args.seed, dest, device, epochs=args.epochs, batchsize=args.batch_size)
        raw, brier = test_predictions(net, data, name, args.draws)
        np.savez(dest / "factual.npz", prediction=raw, test_idx=data["test_idx"])
        if name not in ("assist09", "statics", "oulad") and np.all(data["M"] == 1):
            times = [k for k in (0, 5, 10) if k < data["A"].shape[1]]
            np.savez(dest / "estimates.npz", **predict(net, data, draws=args.draws, times=times))
        save(
            dest / "complete.json",
            dict(
                dataset=name,
                seed=args.seed,
                model="CausalSeqGAN",
                brier=brier,
                draws=args.draws,
                inputs=check_data(data),
                generator=digest((args.checkpoint or dest) / "generator.pt"),
                outputs={p.name: digest(p) for p in dest.glob("*.npz")},
            ),
        )
        print(f"{name}   held-out Brier {brier:.6f}   {dest}")
    return 0
