"""Preflight, numerical replay and common model selection on the frozen benchmark."""

import gc
import tempfile
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from scripts.revision import irt
from src.trajectory_training import fit, predict, reload_gen, save

from . import evaluate
from .common import (
    BASE,
    BENCHMARK,
    ROOT,
    SEEDS,
    check_data,
    digest,
    fit_predict,
    lock,
    read,
    signature,
)

LAB = ROOT / "test/causal_lab_20261226"
OUT = BASE / "fair"
CFG = read(ROOT / "configs/revision.json")
PLAN = [name for e in evaluate.ENVIRONMENTS for name in evaluate.worlds(e)]
ANCHORS = ("dkt", "multi_0_711")


def status(stage, **kw):
    msg = dict(time=datetime.now().astimezone().isoformat(), phase=stage, **kw)
    save(OUT / "status.json", msg)
    print(msg, flush=True)


def load_data(name):
    if name == "dkt":
        with np.load(ROOT / "data/dkt_synth.npz") as z:
            data = {k: z[k][:, :30].copy() for k in ("X", "A", "T", "Y", "M")}
        data.update(irt.split(len(data["X"]), CFG))
    else:
        mode, strength, seed = name.split("_")
        data, truth = irt.generate(
            CFG, int(seed), 2 if mode == "binary" else 3, float(strength), mode == "visible"
        )
        with np.load(BENCHMARK / "datasets" / name / "oracle.npz") as z:
            for k in ("budget", "cost", "fixed", "pulse"):
                if k in truth:
                    np.testing.assert_array_equal(z[k], truth[k])
        del truth
    assert check_data(data) == read(BENCHMARK / "datasets" / name / "inputs.json")
    return data


def gate():
    gc.collect()
    torch.cuda.empty_cache()
    while torch.cuda.mem_get_info()[0] < 3 * 1024**3:
        status("waiting_for_vram")
        time.sleep(45)


def replay(name, data, device):
    out = OUT / "replay" / name
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "checked.json"
    if stamp.exists():
        return read(stamp)
    rows = []
    for seed in SEEDS:
        src = LAB / "locked" / name / str(seed)
        note = read(src / "complete.json")
        assert note["signature"] == digest(LAB / "locked/protocol.json")
        assert all(digest(src / k) == v for k, v in note["hashes"].items())
        with np.load(src / "estimates.npz") as z:
            expected = dict(z)

        def difference(net):
            pred = predict(net, data)
            assert set(pred) == set(expected)
            return {k: float(np.abs(expected[k] - pred[k]).max()) for k in pred}

        diffs = difference(reload_gen(src, device))
        assert max(diffs.values()) < 1.0e-5, (name, seed, diffs)
        record = dict(seed=seed, replay=diffs, hash=note["estimates_sha256"])
        if name in ANCHORS and seed == 42:
            status("refit_default", dataset=name)
            net = fit(data, seed, out, device)
            record["refit"] = difference(net)
            record["refit_epoch"] = read(out / "fit.json")["chosen"]
            record["archived_epoch"] = read(src / "fit.json")["chosen"]
            record["refit_max"] = max(record["refit"].values())
            print("Independent fit", record, flush=True)
        rows.append(record)
    save(stamp, rows)
    return rows


def run():
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(parents=True, exist_ok=True)
    files = signature()
    for n in ("fair.py", "evaluate.py", "protocol.md"):
        files[n] = digest(Path(__file__).with_name(n))
    files["score"] = digest(ROOT / "scripts/revision/scores.py")
    old = read(LAB / "locked/protocol.json")
    assert all(digest(ROOT / k) == v for k, v in old["files"].items())
    lock(
        OUT / "protocol.json",
        dict(
            plan=PLAN,
            files=files,
            weights=digest(LAB / "locked/protocol.json"),
            torch=str(torch.__version__),
            baseline=digest(BENCHMARK / "manifest.json"),
        ),
    )
    args = Namespace(
        model_root=OUT / "predictions",
        verify_frozen=False,
        require_order=True,
        environments=list(evaluate.ENVIRONMENTS),
    )
    if (OUT / "complete.json").exists():
        assert all(
            digest(OUT / n) == d for n, d in read(OUT / "complete.json")["checksums"].items()
        )
        return
    started = time.time()
    results = {}
    for i, name in enumerate(PLAN):
        status("training", dataset=name, completed=i, total=len(PLAN))
        gate()
        data = load_data(name)
        results[name] = replay(name, data, "cuda")
        gate()
        fit_predict(data, args.model_root / name, "cuda", full=True)
        del data
        status(
            "trained", dataset=name, completed=i + 1, total=len(PLAN), elapsed=time.time() - started
        )
    save(OUT / "replay.json", results)
    evaluate.preflight(args)
    status("paired_scoring")
    report = OUT / "report"
    if not report.exists():
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            evaluate.tables(args, Path(tmp))
            Path(tmp).rename(report)
    stamp = read(report / "summary.json")
    assert stamp["unverified_orders"] == 0 and stamp["predictions"] == 342
    files = [
        *report.glob("*.csv"),
        report / "summary.json",
        OUT / "replay.json",
        OUT / "protocol.json",
    ]
    files += list(args.model_root.glob("*/selection.json"))
    save(
        OUT / "complete.json",
        dict(
            checksums={p.relative_to(OUT).as_posix(): digest(p) for p in files},
            datasets=len(PLAN),
            fits=4 * len(PLAN),
            replays=3 * len(PLAN),
            refits={key: results[key][0]["refit_max"] for key in ANCHORS},
        ),
    )
    status("done", completed=len(PLAN), total=len(PLAN))


if __name__ == "__main__":
    run()
