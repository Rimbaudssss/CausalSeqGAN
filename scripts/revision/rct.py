"""Participant-disjoint, single-step RCT benchmark and attribution checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

from scripts.revision.rct_endpoints import RCT88, raw_decisions, raw_references, training_threshold
from scripts.revision.rct_scores import (
    BOOT_SEED,
    LABELS_ALL,
    MODELS,
    analyse,
    write_csv,
)
from src.config import CAUSALSEQGAN_ID
from src.data_rct import DATASET_DIRS, build_tasks, load_benchmark_data
from src.model.effect_head import CausalSeqGANEffectHead
from src.rct import (
    STATISTICAL_MODELS,
    assign_participant_folds,
    estimate_statistical_values,
    experiment_task_arm_sample_weights,
    fit_feature_transform,
    make_contextual_batch,
    model_knobs,
    model_meta,
    split_audit,
    train_or_load_model,
)

NEURAL = [CAUSALSEQGAN_ID, "crn", "vae", "rcgan", "diffusion", "timegan"]
ARM_COLUMNS = ["model_value_t0", "model_value_t1"]
IDENTITY = ["task_key", "task_id", "experiment_id", "independent_measure_pair", "dependent_measure"]
CONFIG = Path("configs/rct.json")
EXPECTED = {
    RCT88: (86, 44, 76216),
    "assistments_las2016": (22, 22, 14947),
    "assistments_abtest_study2": (10, 10, 6960),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def settings(smoke):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    common = cfg["common"] | dict(timegan_epochs=[3, 0, 5], mc_samples=20, resume=False)
    if (common["scm_epochs"], common["scm_d_k"], common["scm_y_head_mode"]) != (
        [40, 0, 0],
        16,
        "factorized_binary_treatment",
    ):
        raise ValueError("Unexpected common CausalSeqGAN settings")
    if smoke:
        common.update(
            scm_epochs=[1, 0, 0],
            gan_epochs=[1, 1, 1],
            timegan_epochs=[1, 0, 1],
            epochs=1,
            diff_steps=2,
            mc_samples=2,
        )
    args = SimpleNamespace(**common)
    return dict(
        smoke=smoke,
        seeds=[42] if smoke else [42, 43, 44],
        fold_seed=2026110201,
        folds=3,
        draws=64 if smoke else 10000,
        bootstrap_seed=BOOT_SEED,
        common=common,
        knobs={model: model_knobs(model, args) for model in NEURAL},
    )


def synthetic():
    rng = np.random.default_rng(742)
    frames = []
    for exp, contrast in enumerate(["Control vs. treatment", "Adaptive vs. fixed"]):
        ids = np.arange(180)
        prior = rng.random(len(ids))
        arm = rng.integers(2, size=len(ids))
        frames.append(
            pd.DataFrame(
                dict(
                    experiment_id=f"synthetic{exp}",
                    independent_measure_pair=contrast,
                    dependent_measure="posttest",
                    condition=arm,
                    student_id=ids,
                    student_prior_average_correctness=prior,
                    assignment_completed=1,
                    normalized_student_learning=rng.normal(size=len(ids)) + 0.2 * arm + prior - 0.5,
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_sources(config):
    splits, audits, sources, files = {}, [], {}, {}
    for source in [RCT88] if config["smoke"] else EXPECTED:
        if config["smoke"]:
            raw = synthetic()
        else:
            root = DATASET_DIRS[source]
            raw, _ = load_benchmark_data(source, root)
            files.update({str(p): digest(p) for p in root.rglob("*.csv")})
        tasks, rows = build_tasks(raw, min_n=100, min_arm=30, max_tasks=0)
        size = (len(tasks), tasks.experiment_id.nunique(), len(rows))
        if not config["smoke"] and size != EXPECTED[source]:
            raise ValueError(f"Unexpected inventory for {source} {size}")
        if rows.student_id.isna().any() or not rows.y_binary.isin([0, 1]).all():
            raise ValueError("Invalid student ID or binary endpoint")
        rows["student_id"] = rows.student_id.astype(str)
        assignment, info = assign_participant_folds(
            rows, folds=3, seed=config["fold_seed"], min_fold_arm=8, attempts=128
        )
        audit = split_audit(rows, assignment, dataset=source, folds=3)
        audits.append(audit)
        info["cross_experiment_students"] = int(
            rows.groupby("student_id").experiment_id.nunique().gt(1).sum()
        )
        splits[source] = info
        sources[source] = (tasks[IDENTITY + ["category"]], rows.assign(fold=assignment))
        print(f"[{source}] tasks={size[0]}, experiments={size[1]}, rows={size[2]}", flush=True)
    return sources, pd.concat(audits, ignore_index=True), splits, files


def prepare(rows, fold, threshold):
    train_mask = rows.fold.ne(fold)
    prior = [c for c in rows if "_prior_" in c or c.startswith(("Prior.", "Prior "))]
    data = rows[IDENTITY + ["student_id", "condition", "y_binary", *prior]].copy()
    cut = pd.Series(np.nan, index=rows.index)
    if threshold:
        cut, data["y_binary"] = training_threshold(rows, rows[train_mask])
    training = data[train_mask].copy()
    heldout = data[~train_mask].copy()
    heldout["y_binary"] = heldout.y_binary.astype(np.float64)
    heldout["threshold"] = cut[~train_mask]
    evaluation = data[~train_mask].assign(condition=0, y_binary=0.0)
    x, columns, description = fit_feature_transform(data[prior], training[prior], clip=8)
    if not np.isfinite(x).all() or not set(columns).issubset(prior):
        raise ValueError("Invalid training covariates")
    return training, evaluation, heldout, x, description


@torch.inference_mode()
def predict(generator, evaluation, x, seed, args, device):
    results = []
    for start in range(0, len(evaluation), args.eval_batch_size):
        chunk = evaluation.iloc[start : start + args.eval_batch_size]
        batch = make_contextual_batch(chunk, x, device=device)
        sums = torch.zeros(len(chunk), 2, dtype=torch.float64, device=device)
        for draw in range(args.mc_samples):
            for arm in [0, 1]:
                torch.manual_seed(seed * 1_000_000 + start * args.mc_samples + draw)
                sample = generator.rollout(batch, do_t={0: arm})["Y_prob"]
                sums[:, arm] += sample.reshape(len(chunk))
        results.append((sums / args.mc_samples).cpu().numpy())
    frame = evaluation[["task_key"]].copy()
    frame[ARM_COLUMNS] = np.concatenate(results)
    return frame.groupby("task_key", as_index=False)[ARM_COLUMNS].mean()


def fit_seed(path, tasks, train, evaluation, x, head, seed, args, device):
    meta = model_meta(tasks, x.shape[1])
    weights = experiment_task_arm_sample_weights(train)
    batch = make_contextual_batch(train, x)
    models, timing = {}, {}
    for model in NEURAL:
        start = time.monotonic()
        predictor = train_or_load_model(
            model,
            train_batch=batch,
            meta=meta,
            seed=seed,
            device=device,
            run_dir=path / model,
            args=args,
            sample_weights=weights,
        )
        pred = predict(predictor, evaluation, x, seed, args, device)
        models["neural" if model == CAUSALSEQGAN_ID else model] = pred
        timing[model] = time.monotonic() - start
        del predictor
    for key, prior in [
        (CAUSALSEQGAN_ID, models["neural"]),
        ("head", tasks[["task_key"]].assign(model_value_t0=0.5, model_value_t1=0.5)),
        ("crn_head", models["crn"]),
        ("vae_head", models["vae"]),
    ]:
        start = time.monotonic()
        models[key] = head.predict(tasks, train, evaluation, prior)
        timing[key + "_apply"] = time.monotonic() - start
    groups = [
        (key, subset, evaluation[evaluation.task_key.eq(key)])
        for key, subset in train.groupby("task_key")
    ]
    for model in STATISTICAL_MODELS:
        start = time.monotonic()
        models[model] = pd.DataFrame(
            [
                {
                    "task_key": key,
                    **estimate_statistical_values(model, subset, target, x, seed=seed),
                }
                for key, subset, target in groups
            ]
        )
        timing[model] = time.monotonic() - start
    predictions = pd.concat(
        [
            models[key][["task_key", *ARM_COLUMNS]].assign(
                seed=seed, model=key, label=LABELS_ALL[key]
            )
            for key in MODELS
        ],
        ignore_index=True,
    )
    if (
        len(predictions) != len(tasks) * len(MODELS)
        or predictions.duplicated(["model", "task_key"]).any()
    ):
        raise ValueError("Incomplete fold predictions")
    p = predictions[ARM_COLUMNS].to_numpy()
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Nonfinite or invalid arm probabilities")
    save_json(path / "times.json", timing)
    return predictions


def fit_fold(target, source, tasks, rows, audit, fold, config, device, threshold):
    train, evaluation, heldout, x, transform = prepare(rows, fold, threshold)
    path = target / source / f"fold_{fold}"
    path.mkdir(parents=True, exist_ok=True)
    save_json(path / "features.json", transform)
    hp = path / "effect_head.json"
    if not hp.is_file():
        head = CausalSeqGANEffectHead().fit(tasks, train, source=source, outer_fold=fold)
        tmp = hp.with_suffix(".json.tmp")
        head.save(tmp)
        tmp.replace(hp)
    head = CausalSeqGANEffectHead.load(hp)
    predictions = []
    for seed in config["seeds"]:
        folder = path / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        result = folder / "predictions.csv"
        stamp = folder / "complete.json"
        if not stamp.is_file():
            start = time.monotonic()
            print(f"[start] {folder}", flush=True)
            frame = fit_seed(
                folder,
                tasks,
                train,
                evaluation,
                x,
                head,
                seed,
                SimpleNamespace(**config["common"]),
                device,
            )
            write_csv(result, frame)
            files = {
                p.relative_to(folder).as_posix(): digest(p)
                for p in folder.rglob("*")
                if p.is_file() and p != stamp
            }
            save_json(stamp, files)
            print(f"[done] {folder} {time.monotonic() - start:.1f}s", flush=True)
        for name, expected in json.loads(stamp.read_text()).items():
            if digest(folder / name) != expected:
                raise ValueError(f"Corrupted fold artifact {folder / name}")
        predictions.append(pd.read_csv(result, float_precision="round_trip"))
    ref = heldout.groupby(["task_key", "condition"]).y_binary.mean().unstack()
    ref.columns = ["fold_true_value_t0", "fold_true_value_t1"]
    ref["threshold"] = heldout.groupby("task_key").threshold.first()
    details = audit[(audit.dataset == source) & (audit.fold == fold)]
    details = details.merge(tasks, on="task_key", validate="one_to_one").join(ref, on="task_key")
    combined = pd.concat(predictions).merge(details, on="task_key", validate="many_to_one")
    combined["selected_arm"] = combined.model_value_t1.ge(combined.model_value_t0).astype(int)
    combined["selected_arm_value"] = np.where(
        combined.selected_arm, combined.fold_true_value_t1, combined.fold_true_value_t0
    )
    combined["fold_true_ate"] = combined.fold_true_value_t1 - combined.fold_true_value_t0
    combined["predicted_ate"] = combined.model_value_t1 - combined.model_value_t0
    write_csv(path / "fold_predictions.csv", combined)
    observed = heldout[["task_key", "student_id", "condition", "y_binary"]].assign(
        dataset=source, fold=fold
    )
    return combined, observed


def run(args):
    config = settings(args.smoke)
    out = args.out / "smoke" if args.smoke else args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")
    sources, audit, splits, data_files = load_sources(config)
    logs = {}
    if not args.smoke:
        raw, logs = raw_references(sources[RCT88][1], args.rct88_logs)
    code = [
        *Path("src/model").glob("*.py"),
        *Path("scripts/revision").glob("rct*.py"),
        *Path("src/baselines").glob("*.py"),
        Path("src/eval/rct_benchmark.py"),
        *(
            Path(f"src/{name}.py")
            for name in ["training", "data_rct", "rct", "config", "interventions", "data"]
        ),
    ]
    versions = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        torch=torch.__version__,
        sklearn=sklearn.__version__,
    )
    manifest = dict(
        config=config,
        splits=splits,
        source_files={str(p): digest(p) for p in code},
        versions=versions,
        device=str(device),
        data=data_files,
        assignment_logs=logs,
    )
    frozen = out / "manifest.json"
    if frozen.is_file() and json.loads(frozen.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Protocol or input changed. Use a new output directory.")
    save_json(frozen, manifest)
    write_csv(out / "split_audit.csv", audit)
    if not args.smoke:
        write_csv(out / "original_units.csv", raw)
    parts = {}
    for endpoint in ["published", "training_cutoff"]:
        target = out / endpoint
        target.mkdir(exist_ok=True)
        for source, (tasks, rows) in sources.items():
            if endpoint == "training_cutoff" and source != RCT88:
                continue
            for fold in range(3):
                parts[(source, fold)] = fit_fold(
                    target,
                    source,
                    tasks,
                    rows,
                    audit,
                    fold,
                    config,
                    device,
                    endpoint == "training_cutoff",
                )
        folds, observed = [pd.concat(items, ignore_index=True) for items in zip(*parts.values())]
        write_csv(target / "fold_predictions.csv", folds)
        analyse(folds, observed, target, config["seeds"], config["draws"])
        if not args.smoke:
            records, summary = raw_decisions(folds, raw)
            write_csv(target / "original_unit_decisions.csv", records)
            write_csv(target / "original_unit_sensitivity.csv", summary)
        print(f"[reported] {target} {len(folds)} predictions", flush=True)
    save_json(out / "complete.json", {"manifest": digest(frozen), "smoke": args.smoke})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--rct88-logs", type=Path, help="Directory with one exp_alogs.csv per experiment"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
