"""One recoverable job of the registered experiment."""

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import fit, irt, reference, scores, simulation, utility


def dataset(name, cfg, root, out):
    truth = None
    if name == "dkt":
        path = Path("data/dkt_synth.npz")
        if fit.digest(path) != "f42321616e26f02a8c9637f02ea08e38ef5bf1f82539413f561e710fd3c49652":
            raise ValueError("Unrecognised DKT archive")
        n = cfg["train"] + cfg["validation"] + cfg["test"]
        with np.load(path) as z:
            assert tuple(z["policy_names"].astype(str)) == irt.FIXED
            data = {k: z[k][:n, : cfg["steps"]].copy() for k in ("X", "A", "T", "Y", "M")}
            data.update(irt.split(n, cfg))
            ids = data["test_idx"]
            truth = dict(
                pulse=z["Y_cf"][ids][:, cfg["t0"]], fixed=z["Y_policy"][ids, :, : cfg["steps"]]
            )
    elif name in cfg["obs"]:
        folder = root / "observations"
        path = folder / (name + ".npz")
        if (
            fit.digest(path)
            != json.loads(path.with_suffix(".json").read_text())["prediction"]["sha256"]
        ):
            raise ValueError("Prepared arrays differ from raw-data audit")
        with np.load(path) as z:
            data = dict(z)
        if cfg.get("smoke"):
            for key, target in (
                ("train_idx", "train"),
                ("val_idx", "validation"),
                ("test_idx", "test"),
            ):
                data[key] = data[key][: cfg[target]]
    else:
        mode, amount, seed = name.split("_")
        data, truth = irt.generate(
            cfg, int(seed), 2 if mode == "binary" else 3, float(amount), mode == "visible"
        )
    data["name"] = name
    sets = [set(data["learner_group"][data[k]]) for k in ("train_idx", "val_idx", "test_idx")]
    assert all(sets) and sum(map(len, sets)) == len(set.union(*sets))
    assert np.all(np.diff(data["M"].astype(float), axis=1) <= 0)
    assert np.isin(data["Y"][data["M"] > 0], [0, 1]).all()
    if truth is not None:
        assert all(np.isfinite(array).all() for array in truth.values())
        np.savez(out / "oracle.npz", **truth)
    np.savez(
        out / "split.npz",
        **{k: data[k] for k in ("learner_group", "train_idx", "val_idx", "test_idx")},
    )
    import hashlib

    hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in data.items() if k != "name"}
    ledger = out / "inputs.json"
    if ledger.exists() and json.loads(ledger.read_text()) != hashes:
        raise RuntimeError("Dataset changed since previous run")
    fit.write(ledger, hashes)
    return data, truth


def ablations(name, cfg):
    if name in cfg["obs"]:
        return cfg["obs_ablations"]
    if name == "dkt" or name.startswith(("binary_", "multi_0_")):
        return cfg["ablations"]
    return []


def assess(data, truth, cfg, device, ckpt, seed, method, folder):
    from . import probes

    stamp = folder / "complete.json"
    if stamp.is_file():
        if json.loads(stamp.read_text())["sha256"] != fit.digest(ckpt):
            raise ValueError("Results and model no longer match")
        return
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    wrapper = fit.load(ckpt, device)
    if truth is not None:
        pred = simulation.oracle_predictions(wrapper, data, cfg, device)
        np.savez(folder / "estimates.npz", **pred)
        scores.score(pred, truth, cfg, folder)
    elapsed = time.perf_counter() - start
    probabilities = simulation.factual(wrapper, data, device, cfg["draws"])
    if probabilities is not None:
        np.save(folder / "factual.npy", probabilities[data["test_idx"]])
    if data["name"] in [*cfg["obs"], "dkt"]:
        fake, _ = simulation.simulate(
            wrapper, data, data["train_idx"], device, 1, 12031, causal=False, sample=True
        )
        utility.evaluate(data, fake, probabilities, folder, seed, cfg["student_bootstrap"])
    elif probabilities is not None:
        ids = data["test_idx"]
        y = data["Y"][ids]
        result, _ = utility.score(
            y.flatten(),
            probabilities[ids].flatten(),
            np.repeat(ids, y.shape[1]),
            seed,
            cfg["student_bootstrap"],
        )
        fit.write(
            folder / "utility.json", {"factual_" + key: value for key, value in result.items()}
        )
    if method == "scm_causal":
        probes.evaluate(
            wrapper.model,
            data,
            device,
            folder,
            seed,
            check_prefix=data["name"] == "dkt" and folder.parent.name == "scm_causal",
        )
    fit.write(
        stamp,
        dict(
            checkpoint=str(ckpt),
            sha256=fit.digest(ckpt),
            eval_seconds=time.perf_counter() - start,
            rollout_seconds=elapsed,
        ),
    )


def study(name, cfg, device, root):
    from . import direct

    out = root / "datasets" / name
    out.mkdir(parents=True, exist_ok=True)
    data, truth = dataset(name, cfg, root, out)
    windows, props = reference.build(data, cfg, out, device)
    print(name, "supported window starts", len(windows), flush=True)
    if truth is not None and "budget" in truth:
        direct_values = direct.evaluate(data, props, out, cfg["split_seed"])
        np.savez(out / "direct.npz", **direct_values)
    errors = {}
    selection = {}
    for method in cfg["methods"]:
        print(name, "validation", method, flush=True)
        try:
            selection[method] = fit.select(
                data, cfg, method, windows, out / "validation" / method, device
            )
        except Exception:
            errors["selection_" + method] = traceback.format_exc()
            print(errors["selection_" + method], flush=True)
    for label in cfg["methods"] + ablations(name, cfg):
        method = label if label in cfg["methods"] else "scm_causal"
        if method not in selection:
            continue
        lr, chosen = selection[method]
        variant = "full" if label == method else label
        for seed in cfg["model_seeds"]:
            path = out / "models" / label / str(seed)
            start = time.perf_counter()
            print(name, label, seed, "started", flush=True)
            try:
                ckpt = (
                    chosen
                    if variant == "full" and seed == cfg["model_seeds"][0]
                    else fit.fit(data, cfg, method, variant, lr, seed, windows, path, device)
                )
                assess(data, truth, cfg, device, ckpt, seed, method, path)
                print(
                    name,
                    label,
                    seed,
                    "completed",
                    round(time.perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
            except Exception:
                errors[f"{label}_{seed}"] = traceback.format_exc()
                print(errors[f"{label}_{seed}"], flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    fit.write(out / "errors.json", errors)
    if errors:
        raise RuntimeError(f"{len(errors)} unsuccessful fits or assessments in {name}")


def summarise(cfg, root):
    scores.collect(root)
    grouped = {}
    for folder in (root / "datasets").iterdir():
        if folder.name in cfg["obs"] or not (folder / "oracle.npz").is_file():
            continue
        key = folder.name.rsplit("_", 1)[0]
        grouped.setdefault(key, []).append(folder)
    tables = []
    pairs = []
    for key, folders in sorted(grouped.items()):
        raw = {}
        dest = root / "statistics" / key
        dest.mkdir(parents=True, exist_ok=True)
        reps = ["dkt"] if key == "dkt" else [f"{key}_{s}" for s in cfg["data_seeds"]]
        for folder in sorted(folders):
            rep = folder.name
            with np.load(folder / "oracle.npz") as archive:
                truth = dict(archive)
            w = scores.weights(
                len(truth["pulse"]), cfg["student_bootstrap"], cfg["split_seed"] + reps.index(rep)
            )
            for path in folder.glob("models/*/*/estimates.npz"):
                if (path.parent / "complete.json").exists():
                    with np.load(path) as f:
                        raw[rep, path.parent.parent.name, path.parent.name] = scores.draw_scores(
                            dict(f), truth, w
                        )
            if (folder / "direct.npz").is_file():
                with np.load(folder / "direct.npz") as f:
                    for method in f.files:
                        values = f[method]
                        raw[rep, method, "det"] = scores.draw_scores(
                            {"budget": values[:, :, None]}, truth, w
                        )
        if not raw or not all(
            any(k[0] == rep and k[1] == "scm_causal" for k in raw) for rep in reps
        ):
            continue
        scores.comparisons(raw, dest, cfg, reps)
        for filename, tbl in (("primary", tables), ("paired", pairs)):
            path = dest / (filename + ".csv")
            if path.stat().st_size > 5:
                tbl.append(pd.read_csv(path).assign(environment=key))
    if tables:
        pd.concat(tables).to_csv(root / "primary.csv", index=False)
    if pairs:
        pd.concat(pairs).to_csv(root / "paired.csv", index=False)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("job")
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    cfg = manifest["config"]
    device = torch.device(manifest["device"])
    torch.set_num_threads(3)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.48)
    with threadpool_limits(3):
        if args.job in ("rct", "observations", "longitudinal"):
            import importlib

            module = importlib.import_module("scripts.revision." + args.job)
            sys.argv = [args.job, "--out", str(root / args.job)]
            if args.job != "observations":
                sys.argv.extend(["--device", str(device)])
                if cfg.get("smoke"):
                    sys.argv.append("--smoke")
            module.main()
        elif args.job == "summary":
            summarise(cfg, root)
        else:
            study(args.job, cfg, device, root)
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    job = args.job
    if job == "summary":
        files = [*root.glob("*.csv"), *(root / "statistics").rglob("*.csv")]
        if not (root / "primary.csv").is_file() or not (root / "paired.csv").is_file():
            raise ValueError("No comparisons recorded")
    else:
        folder = (
            root / job
            if job in ("observations", "rct", "longitudinal")
            else root / "datasets" / job
        )
        if (
            job == "longitudinal"
            and json.loads((folder / "longitudinal_run.json").read_text())["status"] != "complete"
        ):
            raise ValueError("Missing longitudinal results")
        if job not in ("observations", "rct", "longitudinal"):
            expected = len(cfg["model_seeds"]) * (len(cfg["methods"]) + len(ablations(job, cfg)))
            if len(list(folder.glob("models/*/*/complete.json"))) != expected:
                raise ValueError("Incomplete seed grid")
        files = [f for f in folder.rglob("*") if f.is_file() and f.suffix not in (".log", ".tmp")]
    if not files:
        raise RuntimeError(f"Empty result directory for {job}")
    checksums = {p.relative_to(root).as_posix(): fit.digest(p) for p in files}
    fit.write(
        root / "jobs" / (job + ".json"), dict(job=job, completed=time.time(), artifacts=checksums)
    )


if __name__ == "__main__":
    run()
