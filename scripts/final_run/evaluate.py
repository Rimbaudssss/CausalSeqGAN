"""Compare one locked prediction set with the frozen, forward-only benchmark."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "2"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.revision import scores
from scripts.revision.irt import BUDGET, FIXED

P = ROOT / "results/revision/run_20261225_175257"
S = ROOT / "results/revision/paper_20261225_2001"
CFG = json.loads((P / "manifest.json").read_text(encoding="utf-8"))["config"]
MODEL = "scm_causal"
SEEDS = (42, 43, 44)
ENVIRONMENTS = ("multi_0", "dkt", "binary_0", "multi_0.5", "multi_1", "multi_2", "visible_2")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def worlds(env):
    return ["dkt"] if env == "dkt" else [f"{env}_{j}" for j in (711, 712, 713)]


def source(args, name, method, seed):
    if method == MODEL and not args.verify_frozen:
        return args.model_root / name / str(seed)
    if method == "diffusion":
        return S / "diffusion" / name / str(seed)
    return P / "datasets" / name / "models" / method / str(seed)


def preflight(args):
    check(
        tuple(CFG["model_seeds"]) == SEEDS
        and CFG["data_seeds"] == [711, 712, 713]
        and CFG["student_bootstrap"] == 1000
        and CFG["t0"] == [0, 5, 10]
        and CFG["horizons"] == [1, 5, 10, 20, 30],
        "Unexpected benchmark settings",
    )
    check(len(set(args.environments)) == len(args.environments), "Duplicate environment")
    missing = []
    for env in args.environments:
        for name in worlds(env):
            for method in CFG["methods"]:
                for seed in SEEDS:
                    base = source(args, name, method, seed)
                    if not (base / "estimates.npz").is_file():
                        missing.append(str(base / "estimates.npz"))
    check(not missing, "Missing predictions, no partial ranking allowed\n" + "\n".join(missing))


def roster(base):
    split = read_npz(base / "split.npz")
    hashes = load_json(base / "inputs.json")
    groups = []
    for key, n in (("train_idx", 14000), ("val_idx", 2000), ("test_idx", 4000)):
        ids = split[key]
        check(
            len(ids) == n and hashlib.sha256(ids.tobytes()).hexdigest() == hashes[key],
            f"Incorrect benchmark split in {base}",
        )
        groups.append(split["learner_group"][ids])
    check(np.unique(np.concatenate(groups)).size == 20000, f"Duplicate students in {base}")
    return split["test_idx"]


def load_prediction(args, name, method, seed, ids, truth, log):
    base = source(args, name, method, seed)
    path = base / "estimates.npz"
    sha = digest(path)
    custom = method == MODEL and not args.verify_frozen
    stamp_path = base / "complete.json"
    stamp = {} if custom and not stamp_path.exists() else load_json(stamp_path)
    if method == "diffusion":
        check(
            stamp["masked"] and stamp["outputs"]["estimates.npz"] == sha,
            f"Incorrect diffusion archive at {base}",
        )
        check(
            max(v for k, v in stamp["prefix"].items() if k.endswith("_max_abs")) <= 1e-6,
            f"Diffusion prefix check failed for {base}",
        )
    order = "benchmark"
    if custom:
        order = "unverified"
        if "estimates_sha256" in stamp:
            check(sha == stamp["estimates_sha256"], f"Changed predictions at {base}")
        for parent in (base.parent, base):
            order_file = parent / "test_idx.npy"
            if order_file.is_file():
                np.testing.assert_array_equal(np.load(order_file, allow_pickle=False), ids)
                order = "test_idx.npy"
        if "test_idx_sha256" in stamp:
            check(
                stamp["test_idx_sha256"] == hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                f"Test order differs at {base}",
            )
            order = "test_idx_sha256"
        check(
            not args.require_order or order != "unverified", f"Test order not documented at {base}"
        )
    pred = read_npz(path)
    keys = {"pulse", "fixed"}
    if "budget" in truth and method != "diffusion":
        keys.update(["budget", "cost"])
    check(set(pred) == keys, f"Unexpected prediction keys in {path}: {list(pred)}")
    for key, values in pred.items():
        check(values.shape == truth[key].shape and np.isfinite(values).all(), f"{key} in {path}")
        check(
            values.min() >= 0 and values.max() <= (10 if key == "cost" else 1),
            f"Invalid {key} range in {path}",
        )
    if "cost" in pred:
        check(np.all(pred["cost"][:, :2] == 10), f"Fixed policies did not spend 10 units in {path}")
    fixed = pred["fixed"]
    prefix = np.abs(fixed[:, [0, 1], :10] - fixed[:, [3, 2], :10]).max()
    check(prefix < 1e-5, f"Common prefix mismatch in {path}, check the MC coupling")
    log.append(
        dict(
            dataset=name,
            method=method,
            seed=seed,
            order=order,
            estimates_sha256=sha,
            prefix_max_abs=float(prefix),
        )
    )
    return pred


def point(pred, truth, k, row, decisions=None):
    if "pulse" in pred:
        a, b = [u["pulse"][:, 0, :, :k].mean(-1, dtype=float) for u in (pred, truth)]
        error = (a[:, 1:] - a[:, :1]) - (b[:, 1:] - b[:, :1])
        row.update(
            pehe=np.sqrt(np.mean(error**2, axis=0)).mean(), ate_error=np.abs(error.mean(0)).mean()
        )
    for key, label, end, start in (
        ("fixed", "fixed", k, 0),
        ("fixed", "timing", 20, 2),
        ("budget", "budget", 20, 0),
    ):
        if key not in pred or (label != "fixed" and k != 30):
            continue
        p, q = [u[key][:, start:, :end].mean((0, 2), dtype=float) for u in (pred, truth)]
        chosen, best = p.argmax(), q.argmax()
        regret = q[best] - q[chosen]
        row[label + "_regret"] = regret
        row[label + "_value_mae"] = np.abs(p - q).mean()
        if decisions is not None:
            labels = BUDGET if key == "budget" else FIXED[start:]
            for j, policy in enumerate(labels):
                decisions.append(
                    dict(
                        dataset=row["dataset"],
                        method=row["method"],
                        seed=row["seed"],
                        kind=label,
                        K=end,
                        policy=policy,
                        predicted=p[j],
                        truth=q[j],
                        chosen=labels[chosen],
                        optimal=labels[best],
                        regret=regret,
                        estimated_cost=pred["cost"][:, j].mean()
                        if key == "budget" and "cost" in pred
                        else None,
                        true_cost=truth["cost"][:, j].mean() if key == "budget" else None,
                    )
                )
    return row


def score_world(args, env, name, draw_seed, rows, horizons, decisions, log, draws):
    base = P / "datasets" / name
    ids, truth = roster(base), read_npz(base / "oracle.npz")
    arm_count = 2 if env in ("binary_0", "dkt") else 3
    check(
        truth["pulse"].shape == (4000, 3, arm_count, 30) and truth["fixed"].shape == (4000, 4, 30),
        f"Invalid truth for {name}",
    )
    weights = scores.weights(4000, 1000, draw_seed) if env == "multi_0" else None

    def record(method, seed, pred):
        row = dict(environment=env, dataset=name, method=method, seed=seed)
        rows.append(point(pred, truth, 30, row.copy(), decisions))
        if env == "dkt":
            for k in CFG["horizons"]:
                horizons.append(point(pred, truth, k, dict(row, K=k)))
        if weights is not None:
            metrics = scores.draw_scores(pred, truth, weights)
            draws[name, method, seed] = {
                k: v for k, v in metrics.items() if not k.startswith("bias_")
            }

    if arm_count == 3:
        check(
            truth["budget"].shape == (4000, 4, 20) and truth["cost"].max() <= 10,
            f"Incorrect budget oracle at {name}",
        )
        np.testing.assert_array_equal(truth["budget"][:, :2], truth["fixed"][:, 2:, :20])
        direct = read_npz(base / "direct.npz")
        check(set(direct) == {"g_computation"}, f"Unexpected direct estimators at {base}")
        values = direct["g_computation"]
        check(values.shape == (4000, 4) and np.isfinite(values).all(), "Invalid g-computation")
        record("g_computation", "fixed", {"budget": values[:, :, None]})
    for method in CFG["methods"]:
        for seed in SEEDS:
            pred = load_prediction(args, name, method, seed, ids, truth, log)
            record(method, seed, pred)


def aggregate(rows):
    df = pd.DataFrame(rows)
    index = ["environment", "dataset", "method", "seed"]
    melted = df.melt(id_vars=index, var_name="metric").dropna(subset=["value"])
    by = ["environment", "method", "metric"]
    stats = melted.groupby(by + ["dataset"]).value.agg(["mean", "var", "size"]).reset_index()
    check(
        stats["size"].eq(np.where(stats.method == "g_computation", 1, 3)).all(), "Incomplete seeds"
    )
    result = (
        stats.groupby(by)
        .agg(
            mean=("mean", "mean"),
            data_sd=("mean", "std"),
            fit_sd_rms=("var", "mean"),
            n_data=("dataset", "size"),
            n_training=("size", "min"),
        )
        .reset_index()
    )
    check(result.n_data.eq(np.where(result.environment == "dkt", 1, 3)).all(), "Incomplete worlds")
    result["fit_sd_rms"] = np.sqrt(result.fit_sd_rms)
    result["rank"] = result.groupby(["environment", "metric"])["mean"].rank(method="min")
    return result


def compare_frozen(actual, old, keys, cols, verify, method="method"):
    if not verify:
        actual, old = [f.loc[f[method] != MODEL] for f in (actual, old)]
    a, b = [f.set_index(keys)[cols].sort_index() for f in (actual, old)]
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=0, equal_nan=True)


def tables(args, out):
    rows, horizons, decisions, log, draws = [], [], [], [], {}
    for env in args.environments:
        for i, name in enumerate(worlds(env)):
            score_world(
                args, env, name, CFG["split_seed"] + i, rows, horizons, decisions, log, draws
            )
    pd.DataFrame(rows).to_csv(out / "seeds.csv", index=False)
    pd.DataFrame(decisions).to_csv(out / "policies.csv", index=False)
    pd.DataFrame(log).to_csv(out / "inputs.csv", index=False)
    primary = aggregate(rows)
    keys = ["environment", "method", "metric"]
    old = pd.read_csv(S / "tables/primary.csv")
    old = old.loc[old.environment.isin(args.environments) & old.eligible]
    cols = ["mean", "data_sd", "fit_sd_rms", "n_data", "n_training"]
    compare_frozen(primary, old, keys, cols, args.verify_frozen)
    if draws:
        scores.comparisons(draws, out, CFG, worlds("multi_0"))
        bootstrap = pd.read_csv(out / "primary.csv").assign(environment="multi_0")
        compare_frozen(primary.loc[primary.environment == "multi_0"], bootstrap, keys, cols, True)
        compare_frozen(
            bootstrap,
            old.loc[old.environment == "multi_0"],
            keys,
            cols + ["lower", "upper"],
            args.verify_frozen,
        )
        primary = primary.merge(
            bootstrap[keys + ["lower", "upper"]], on=keys, how="left", validate="1:1"
        )
        paired = pd.read_csv(out / "paired.csv").assign(environment="multi_0")
        if args.verify_frozen:
            prior = pd.read_csv(S / "tables/paired.csv")
            prior = prior.loc[
                (prior.environment == "multi_0")
                & (prior.comparison == "baseline")
                & ~prior.metric.str.startswith("bias_")
            ]
            compare_frozen(
                paired,
                prior,
                ["metric", "against"],
                ["delta", "lower", "upper", "p_bootstrap", "p_holm"],
                True,
            )
        paired.to_csv(out / "paired.csv", index=False)
    primary.sort_values(["environment", "metric", "rank", "method"]).to_csv(
        out / "primary.csv", index=False
    )
    current = primary.loc[primary.method == MODEL, keys + ["mean"]]
    previous = current.merge(
        old[keys + ["mean"]], on=keys, suffixes=("", "_previous"), validate="1:1"
    )
    previous["delta"] = previous["mean"] - previous.mean_previous
    previous.to_csv(out / "previous.csv", index=False)
    if horizons:
        df = pd.DataFrame(horizons).rename(
            columns={"fixed_regret": "regret", "fixed_value_mae": "value_mae"}
        )
        fields = ["pehe", "ate_error", "value_mae", "regret"]
        table = df.groupby(["method", "K"])[fields].agg(["mean", "std"])
        table.columns = [f"{x}_{y}" for x, y in table.columns]
        table = table.reset_index()
        compare_frozen(
            table,
            pd.read_csv(S / "tables/dkt_horizons.csv"),
            ["method", "K"],
            list(table.columns[2:]),
            args.verify_frozen,
        )
        table.to_csv(out / "dkt_horizons.csv", index=False)
    metadata = dict(
        environments=args.environments,
        mode="archive_check" if args.verify_frozen else "locked",
        source=str(P if args.verify_frozen else args.model_root),
        unverified_orders=sum(r["order"] == "unverified" for r in log),
        predictions=len(log),
        scores_sha256=digest(Path(scores.__file__)),
        bootstrap="1000 paired students per world, conditional on fitted models, multi_0 only",
        primary_endpoint="multi_0 budget_regret at K=20",
        seed_average="within each world",
        multiplicity="Holm per metric over eligible baselines",
    )
    (out / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_arg = parser.add_mutually_exclusive_group(required=True)
    source_arg.add_argument("--model-root", type=Path)
    source_arg.add_argument(
        "--verify-frozen", action="store_true", help="Use archived CausalSeqGAN only"
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--environments", nargs="+", choices=ENVIRONMENTS, default=["multi_0", "dkt"]
    )
    parser.add_argument("--require-order", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    check(not out.exists(), f"Choose a new directory for the report: {out}")
    preflight(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2), tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tables(args, Path(tmp))
        Path(tmp).rename(out)


if __name__ == "__main__":
    main()
