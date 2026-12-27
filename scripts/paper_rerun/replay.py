"""Re-evaluate new stage checkpoints and build complete, temporally valid comparisons."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.revision import fit, scores, simulation, worker

from .checks import read, require, verify


def load_data(root, name, cfg):
    folder = root / "datasets" / name
    verify(root, name)
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        data, truth = worker.dataset(name, cfg, root, temp)
        require(
            read(folder / "inputs.json") == read(temp / "inputs.json"), "Regenerated data mismatch"
        )
    if truth is not None:
        with np.load(folder / "oracle.npz") as ref:
            for key, value in truth.items():
                np.testing.assert_array_equal(value, ref[key])
    return data, truth


def get_checkpoint(base, method, seed, stage=None):
    info = read(base / "models" / method / str(seed) / "complete.json")
    model = Path(info["checkpoint"])
    require(fit.digest(model) == info["sha256"], "Checkpoint checksum mismatch")
    if stage is not None:
        paths = list(model.parent.glob(f"ckpt_scm_causal_{stage}_ep*.pt"))
        require(len(paths) == 1, f"Missing selected {stage} snapshot")
        model = paths[0]
    return model


def stages(root, folder, cfg, device):
    data, truth = load_data(root, "dkt", cfg)
    base = root / "datasets/dkt"
    ids = data["test_idx"]
    records = []
    for seed in cfg["model_seeds"]:
        for stage in ("A", "B", "C"):
            dest = folder / stage / str(seed)
            dest.mkdir(parents=True, exist_ok=True)
            ckpt = get_checkpoint(base, "scm_causal", seed, stage)
            print("scoring", ckpt, flush=True)
            wrapper = fit.load(ckpt, device)
            pred = simulation.oracle_predictions(wrapper, data, cfg, device)
            scores.score(pred, truth, cfg, dest)
            factual = simulation.factual(wrapper, data, device, cfg["draws"])[ids]
            auc = roc_auc_score(data["Y"][ids].ravel(), factual.ravel())
            effects = pd.read_csv(dest / "effects.csv").query("t0==0 and K==30").iloc[0]
            policy = pd.read_csv(dest / "policies.csv").query("kind=='fixed' and K==30").iloc[0]
            records.append(
                dict(
                    stage=stage,
                    seed=seed,
                    checkpoint=fit.digest(ckpt),
                    pehe=effects.pehe,
                    ate_error=effects.ate_error,
                    value_mae=policy.value_mae,
                    regret=policy.regret,
                    factual_auc=auc,
                )
            )
            if stage == "C":
                previous = base / "models/scm_causal" / str(seed)
                with np.load(previous / "estimates.npz") as saved:
                    for key in ("pulse", "fixed"):
                        np.testing.assert_allclose(pred[key], saved[key], rtol=1e-5, atol=1e-5)
                require(
                    abs(auc - read(previous / "utility.json")["factual_auc"]) < 1e-5,
                    "Final factual AUC mismatch",
                )
    rows = pd.DataFrame(records)
    rows.to_csv(folder / "stage_seeds.csv", index=False)
    rows.groupby("stage")[["pehe", "ate_error", "value_mae", "regret", "factual_auc"]].agg(
        ["mean", "std"]
    ).to_csv(folder / "stage_summary.csv")


def corrected(root, folder, name, cfg, device):
    from . import diffusion, privacy

    data, truth = load_data(root, name, cfg)
    diffusion.run(data, truth, cfg, device, folder)
    if name == "dkt" or name.startswith("binary_"):
        for method in cfg["methods"]:
            for seed in cfg["model_seeds"]:
                target = folder / "membership" / method / str(seed)
                if (target / "privacy.json").is_file():
                    continue
                if method == "diffusion":
                    model = diffusion.load(folder, seed, device)
                else:
                    path = get_checkpoint(root / "datasets" / name, method, seed)
                    model = fit.load(path, device)
                print("membership", name, method, seed, flush=True)
                privacy.evaluate(model, data, target, seed, device)
    for seed in cfg["model_seeds"]:
        if truth is not None:
            with np.load(folder / str(seed) / "estimates.npz") as pred:
                for key in ("fixed", "pulse"):
                    require(
                        pred[key].shape == truth[key].shape and np.isfinite(pred[key]).all(),
                        "Invalid temporal estimate",
                    )
        if name in cfg["obs"] + ["dkt"]:
            require((folder / str(seed) / "utility.json").exists(), "Missing conditional utility")


def extract(base, kind):
    if kind == "utility":
        return pd.DataFrame([read(base / "utility.json")])
    return pd.read_csv(base / (kind + ".csv"))


def paper_summaries(out, frames, cfg):
    dest = out / "tables"
    keys = ["dataset", "method", "training_seed"]
    metrics = ["pehe", "ate_error", "value_mae", "regret"]

    def summary(df, by, cols, filename):
        counts = df.groupby(by).size()
        require(counts.eq(len(cfg["model_seeds"])).all(), "Seed count for " + filename)
        result = df.groupby(by)[cols].agg(["mean", "std"])
        result.columns = ["_".join(t) for t in result.columns]
        result.to_csv(dest / filename)

    util = pd.concat(frames["utility"], ignore_index=True)
    require(not util.duplicated(keys).any(), "Duplicate utility rows")
    summary(
        util,
        keys[:2],
        [f"{k}_{m}" for k in ("trtr", "tstr", "factual") for m in ("auc", "brier", "ece")],
        "utility_summary.csv",
    )
    effects = pd.concat(frames["effects"], ignore_index=True)
    policies = pd.concat(frames["policies"], ignore_index=True)
    edkt = effects.query("dataset=='dkt' and t0==0 and action==1")
    pdkt = policies.query("dataset=='dkt' and kind=='fixed' and policy=='never'")
    dkt = edkt.merge(
        pdkt[[*keys, "K", "value_mae", "regret"]], on=[*keys, "K"], validate="one_to_one"
    )
    dkt = dkt.merge(util[[*keys, "factual_auc"]], on=keys, validate="many_to_one")
    primary = dkt[dkt.method.isin(cfg["methods"])]
    require(len(primary) == 90, "Incomplete DKT horizon table")
    summary(primary, ["method", "K"], metrics, "dkt_horizons.csv")
    variants = dkt[dkt.method.isin(["scm_causal", *cfg["ablations"]]) & dkt.K.eq(30)]
    extra = pd.read_csv(out / "stages" / "stage_seeds.csv").query("stage!='C'").copy()
    extra["method"] = extra.stage.map({"A": "stage_A", "B": "stage_A_B"})
    ablation = pd.concat([variants, extra], ignore_index=True)
    require(len(ablation) == 36, "Incomplete DKT component table")
    summary(ablation, ["method"], metrics + ["factual_auc"], "dkt_components.csv")
    privacy = pd.concat(frames["privacy"], ignore_index=True)
    summary(
        privacy,
        keys[:2],
        [
            "attack_auc",
            "attack_balanced_acc",
            "answer_match.generated",
            "answer_match.heldout",
            "summary_match.generated",
            "summary_match.heldout",
        ],
        "privacy_summary.csv",
    )


def aggregate(root, out, cfg):
    """Recompute paired intervals and ranks without letting the bidirectional model enter."""
    manifest = read(root / "manifest.json")
    groups = {}
    for name in manifest["jobs"]:
        if name in ("rct", "longitudinal", "observations", "summary"):
            continue
        groups.setdefault(name.rsplit("_", 1)[0], []).append(name)
    frames = {k: [] for k in ("effects", "curves", "policies", "utility")}
    masks = []
    primary = []
    pairs = []
    for key, names in groups.items():
        raw = {}
        for j, name in enumerate(sorted(names)):
            parent = root / "datasets" / name
            corrected = out / "diffusion" / name
            synth = name not in cfg["obs"]
            if synth:
                with np.load(parent / "oracle.npz") as f:
                    truth = dict(f)
                weights = scores.weights(
                    len(truth["pulse"]), cfg["student_bootstrap"], cfg["split_seed"] + j
                )
                if (parent / "direct.npz").exists():
                    with np.load(parent / "direct.npz") as f:
                        for method in f.files:
                            raw[name, method, "fixed"] = scores.draw_scores(
                                {"budget": f[method][:, :, None]}, truth, weights
                            )
            for method in cfg["methods"] + worker.ablations(name, cfg):
                for seed in cfg["model_seeds"]:
                    base = (
                        corrected / str(seed)
                        if method == "diffusion"
                        else parent / "models" / method / str(seed)
                    )
                    if synth:
                        with np.load(base / "estimates.npz") as f:
                            raw[name, method, seed] = scores.draw_scores(dict(f), truth, weights)
                    for kind in frames:
                        if (kind == "utility" and name not in cfg["obs"] + ["dkt"]) or (
                            kind != "utility" and not synth
                        ):
                            continue
                        frame = extract(base, kind)
                        frames[kind].append(
                            frame.assign(dataset=name, method=method, training_seed=seed)
                        )
                    if (name == "dkt" or name.startswith("binary_")) and method in cfg["methods"]:
                        record = read(
                            corrected / "membership" / method / str(seed) / "privacy.json"
                        )
                        masks.append(
                            pd.json_normalize(record).assign(
                                dataset=name, method=method, training_seed=seed
                            )
                        )
        if raw:
            folder = out / "tables" / key
            folder.mkdir(parents=True, exist_ok=True)
            scores.comparisons(raw, folder, cfg, sorted(names))
            primary.append(pd.read_csv(folder / "primary.csv").assign(environment=key))
            pairs.append(pd.read_csv(folder / "paired.csv").assign(environment=key))
    frames.update(privacy=masks, primary=primary, paired=pairs)
    for name, tables in frames.items():
        merged = pd.concat(tables, ignore_index=True)
        merged.to_csv(out / "tables" / (name + ".csv"), index=False)
    paper_summaries(out, frames, cfg)
    require(len(masks) == 72, "Expected 4 datasets, 6 methods and 3 seeds for membership checks")
    require(len(primary) == 7, "Missing simulation environment")
    fit.write(
        out / "tables" / "coverage.json",
        dict(
            temporal_datasets=22,
            masked_diffusion_fits=88,
            ranked_environments=7,
            privacy_runs=len(masks),
            excluded_from_temporal_ranking="bidirectional diffusion",
        ),
    )
