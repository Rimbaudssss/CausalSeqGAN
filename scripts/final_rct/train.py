"""Estimate paired arm risks with the shared trajectory generator under random assignment."""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.revision import rct
from src.interventions import FAMILIES, intervention_family
from src.model.trajectory import CausalSeqGAN, Critic
from src.rct import experiment_task_arm_sample_weights, fit_feature_transform

BASE = Path("results/final_20261227/rct")
SCRIPTS = Path("scripts/final_rct")
REFERENCE = Path("results/revision/audit_20261226/rct/corrected/training_cutoff")
SEEDS = [42, 43, 44]
DIRECT = "csg_direct"
DIAG = ["csg_crossfit", "no_neural"]
CFG = dict(smoke=False, fold_seed=2026110201)
EPOCHS = 32
SPLITS = {
    "assistments_abtest_study2": "881cd76ef059262a0e0c4099b543ffac8bc1b7c4649f936a6a5f9ff5575f9bc8",
    "assistments_las2016": "83025a64e24a8a865d1f0afbf7d4b75ba5d1472fefb4b7c00c2def3df3229da8",
    "assistments_rct88": "b2637a6ba3be08d48d348adfbbee02346c9391b3032d9e954f71b4b948981a6b",
}


def status(phase, **fields):
    info = dict(time=datetime.now().astimezone().isoformat(), phase=phase, **fields)
    rct.save_json(BASE / "status.json", info)
    print(info, flush=True)


def family(pair):
    return FAMILIES[5] if pair == "Multiple Choice vs. Fill-In" else intervention_family(pair)


def sources():
    data, _, splits, files = rct.load_sources(CFG)
    assert {k: v["assignment_sha256"] for k, v in splits.items()} == SPLITS
    frames = []
    for name, (tasks, raw) in data.items():
        conflict = raw.groupby(["task_key", "student_id"]).condition.transform("nunique").gt(1)
        assert (
            conflict.sum()
            == {rct.RCT88: 8, "assistments_abtest_study2": 2, "assistments_las2016": 0}[name]
        )
        rows = raw.loc[~conflict].copy().reset_index(drop=True)
        assert not rows.duplicated(["task_key", "student_id"]).any()
        assert rows.groupby("student_id").fold.nunique().max() == 1
        assert rows.groupby(["task_key", "fold", "condition"]).size().min() >= 8
        rows["family"] = rows.independent_measure_pair.map(family)
        data[name] = (tasks, rows)
        frames.append(
            rows[["task_key", "student_id", "experiment_id", "family"]].assign(dataset=name)
        )
    all_rows = pd.concat(frames, ignore_index=True)
    assert len(all_rows) == 98113
    counts = all_rows.drop_duplicates(["dataset", "task_key"]).family.value_counts()
    assert counts.reindex(FAMILIES).tolist() == [32, 26, 21, 18, 13, 8]

    def stats(scope, group, frame):
        def nuniq(key):
            return len(frame[["dataset", key]].drop_duplicates())

        return dict(
            scope=scope,
            group=group,
            rows=len(frame),
            participants=nuniq("student_id"),
            tasks=nuniq("task_key"),
            experiments=nuniq("experiment_id"),
        )

    parts = [stats("overall", "overall", all_rows)]
    for field in ("dataset", "family"):
        parts.extend(stats(field, k, v) for k, v in all_rows.groupby(field))
    rct.write_csv(BASE / "composition.csv", pd.DataFrame(parts))
    return data, splits, files


def endpoint(data, fit, source):
    if source == rct.RCT88:
        avg = fit.groupby("task_key").normalized_student_learning.mean()
        cuts = data.task_key.map(avg)
        assert cuts.notna().all()
        y = data.normalized_student_learning.gt(cuts).astype(float)
        return y.where(
            data.dependent_measure.ne("completion"), data.assignment_completed.astype(float)
        )
    assert data.dependent_measure.eq("completion").all()
    return data.assignment_completed.astype(float)


def inputs(rows, source, fold, primary):
    train = rows.fold.ne(fold) if primary else rows.fold.eq(fold)
    fitting = rows[train]
    assert set(fitting.student_id).isdisjoint(rows.loc[~train, "student_id"])
    tr = fitting[["task_key", "experiment_id", "task_id", "condition"]].copy()
    tr["target"] = endpoint(fitting, fitting, source)
    held = rows.loc[~train, ["task_key", "task_id"]].copy()
    cols = [c for c in rows if "_prior_" in c or c.startswith(("Prior.", "Prior "))]
    x, included, desc = fit_feature_transform(rows[cols], fitting[cols], clip=8)
    assert np.isfinite(x).all() and set(included).issubset(cols)
    return tr, held, x, desc


def assigned(model, x, a, action):
    zero = torch.zeros_like(a, dtype=x.dtype)
    _, dot, base, _ = model.features(x, a, zero)
    logits = model.effects(base, zero, action)
    risk = ((logits[..., None] + model.hidden[0] * model.grid).sigmoid() * model.prior).sum(-1)
    context = torch.cat(
        [model.code[action], torch.stack([base.detach(), dot.detach(), zero, zero], -1)], -1
    )
    return risk, context


def covariates(table, x):
    features = torch.as_tensor(x[table.index], dtype=torch.float32)
    item = torch.as_tensor(table.task_id.to_numpy(dtype=np.int64) + 1, dtype=torch.long)[:, None]
    return features, item


def fit(tr, x, seed, path):
    torch.manual_seed(seed)
    features, item = covariates(tr, x)
    action = torch.as_tensor(tr.condition.to_numpy(), dtype=torch.long)[:, None]
    target = torch.as_tensor(tr.target.to_numpy(), dtype=torch.float32)[:, None]
    weight = experiment_task_arm_sample_weights(tr).float()[:, None]
    dims = (x.shape[1], int(item.max()) + 1, 2)
    net = CausalSeqGAN(*dims)
    disc = Critic(2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.025)
    dopt = torch.optim.AdamW(disc.parameters(), lr=0.007)
    for epoch in range(EPOCHS):
        opt.param_groups[0]["lr"] = 0.025 * (0.05 + 0.475 * (1 + np.cos(np.pi * epoch / EPOCHS)))
        for i in torch.randperm(len(tr)).split(1024):
            p, ctx = assigned(net, features[i], item[i], action[i])
            y, w = target[i], weight[i]
            loss = F.binary_cross_entropy(p, y, weight=w, reduction="sum") / w.sum()
            d, g = disc(ctx, p, y, w)
            dopt.zero_grad(set_to_none=True)
            d.backward()
            dopt.step()
            opt.zero_grad(set_to_none=True)
            (loss + 0.15 * g).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
    assert all(torch.isfinite(v).all() for v in net.parameters())
    torch.save(dict(model=net.state_dict(), dims=dims), path / "generator.pt")
    return net.eval()


@torch.inference_mode()
def score(net, held, x):
    assert held.columns.tolist() == ["task_key", "task_id"]
    features, item = covariates(held, x)
    arms = []
    largest = 0.0
    for k in [0, 1]:
        action = torch.full_like(item, k)
        p = assigned(net, features, item, action)[0]
        replay = net.simulate(features, item, action, torch.zeros_like(p), observational=False)[0]
        err = float((replay - p).abs().max())
        assert err <= 1.0e-6 and bool(((p >= 0) & (p <= 1)).all())
        largest = max(largest, err)
        arms.append(p[:, 0].double().numpy())
    return pd.DataFrame(dict(p0=arms[0], p1=arms[1]), index=held.index), largest


def work(rows, source, seed, fold, primary, path):
    tr, held, x, desc = inputs(rows, source, fold, primary)
    rct.save_json(path / "features.json", desc)
    net = fit(tr, x, seed, path)
    arms, err = score(net, held, x)
    if primary:
        risks = arms.groupby(held.task_key).mean()
        risks["n"] = tr.groupby("task_key").size()
        risks["treated"] = tr.groupby("task_key").condition.sum()
        assert not risks.isna().any().any()
        rct.write_csv(path / "arms.csv", risks.reset_index())
    else:
        from .diagnostics import moments

        agg = moments(rows, fold, source, arms.mean(axis=1))
        assert len(agg) == 4 * tr.task_key.nunique()
        rct.write_csv(path / "moments.csv", agg)
    return dict(train=len(tr), evaluation=len(held), simulation_max_error=err, overlap=0)


def directory(primary, seed, source, fold):
    return BASE / ("outer" if primary else "inner") / str(seed) / source / str(fold)


def check(path, manifest):
    info = json.loads((path / "complete.json").read_text())
    assert info["manifest"] == manifest
    assert len(info["checksums"]) == 3
    for key, value in info["checksums"].items():
        assert rct.digest(path / key) == value
    return info


def run(data, splits, files):
    code = [SCRIPTS / x for x in ("protocol.md", "train.py", "diagnostics.py")]
    code += [
        Path("src/model/trajectory.py"),
        Path("src/interventions.py"),
        Path("src/data_rct.py"),
        Path("src/rct.py"),
        Path("scripts/revision/rct.py"),
    ]
    meta = dict(
        files=files,
        splits=splits,
        code={str(p): rct.digest(p) for p in code},
        seeds=SEEDS,
        epochs=EPOCHS,
        torch=str(torch.__version__),
        device="cpu",
        threads=2,
    )
    manifest = BASE / "training_manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == json.loads(json.dumps(meta))
    else:
        rct.save_json(manifest, meta)
    signature = rct.digest(manifest)
    ledger = []
    for primary in (True, False):
        for seed in SEEDS:
            for source, (_, rows) in data.items():
                for fold in range(3):
                    path = directory(primary, seed, source, fold)
                    path.mkdir(exist_ok=True, parents=True)
                    done = path / "complete.json"
                    if not done.exists():
                        status(
                            "fitting",
                            completed=len(ledger),
                            total=54,
                            kind="outer" if primary else "inner",
                            seed=seed,
                            dataset=source,
                            fold=fold,
                        )
                        start = time.monotonic()
                        details = work(rows, source, seed, fold, primary, path)
                        outputs = [
                            "features.json",
                            "generator.pt",
                            "arms.csv" if primary else "moments.csv",
                        ]
                        rct.save_json(
                            done,
                            dict(
                                **details,
                                manifest=signature,
                                elapsed=time.monotonic() - start,
                                checksums={k: rct.digest(path / k) for k in outputs},
                            ),
                        )
                    info = check(path, signature)
                    ledger.append(
                        dict(
                            kind="outer" if primary else "inner",
                            dataset=source,
                            fold=fold,
                            seed=seed,
                            weight=info["checksums"]["generator.pt"],
                            **{k: v for k, v in info.items() if k not in ("manifest", "checksums")},
                        )
                    )
                    rct.write_csv(BASE / "fits.csv", pd.DataFrame(ledger))
    assert len(ledger) == 54
    assert all(rct.digest(Path(k)) == v for k, v in meta["code"].items())
    rct.save_json(BASE / "fit_complete.json", dict(fits=len(ledger), manifest=signature))
