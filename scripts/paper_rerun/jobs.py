"""Side-by-side replication. Never modify a running parent job or its inputs."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

from scripts.revision.run import sources, verify, write


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def code(lane):
    paths = list(Path("scripts/paper_rerun").glob("*.py"))
    if lane == "cpu":
        paths = [p for p in paths if p.stem in ("jobs", "checks", "selection", "__init__")]
    return {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def worker(root, out, job):
    import torch
    from threadpoolctl import threadpool_limits

    from scripts.revision import fit

    from . import checks

    cfg = checks.check_parent(root)
    torch.set_num_threads(2)
    dest = out / job
    dest.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(2):
        if job == "preflight":
            checks.observations(root, dest)
            checks.first_replication(root, dest)
            checks.probe_suffix(root, dest)
            checks.audit_rct(root, dest, published_only=True)
        elif job == "selection":
            from .selection import run

            run(dest)
        elif job == "references":
            checks.audit_rct(root, dest)
        elif job == "tables":
            from .replay import aggregate

            aggregate(root, out, cfg)
        else:
            from . import replay

            device = torch.device("cuda")
            torch.cuda.set_per_process_memory_fraction(0.48)
            if job == "stages":
                replay.stages(root, dest, cfg, device)
            elif job.startswith("diffusion/"):
                replay.corrected(root, dest, job.split("/")[1], cfg, device)
            else:
                raise ValueError(job)
            torch.cuda.synchronize()
    artifacts = {
        f.relative_to(out).as_posix(): fit.digest(f)
        for f in dest.rglob("*")
        if f.is_file() and f.suffix not in (".log", ".tmp", ".part")
    }
    if not artifacts:
        raise RuntimeError(f"Empty {job} result")
    write(
        out / "jobs" / (job.replace("/", "_") + ".json"),
        dict(job=job, completed=now(), artifacts=artifacts),
    )


def launch(args):
    root, out, lane = args.parent, args.out, args.lane
    parent = read(root / "manifest.json")
    if parent["source_sha256"] != sources() or parent["config"].get("smoke"):
        raise ValueError("A matching production parent is required")
    names = [
        s for s in parent["jobs"] if s not in ("rct", "longitudinal", "observations", "summary")
    ]
    jobs = (
        ["preflight", "selection", "references"]
        if lane == "cpu"
        else ["stages", *["diffusion/" + s for s in names], "tables"]
    )
    spec = dict(
        parent=str(root), parent_source=parent["source_sha256"], jobs=jobs, supplement=code(lane)
    )
    frozen = out / (lane + "_manifest.json")
    if not frozen.exists():
        write(frozen, spec)
        with zipfile.ZipFile(
            out / (lane + "_source.zip"), "w", compression=zipfile.ZIP_DEFLATED
        ) as z:
            for name in spec["supplement"]:
                z.write(name)
    elif read(frozen) != spec:
        raise RuntimeError("Supplement source changed")
    env = os.environ.copy()
    env.update(
        PYTHONUTF8="1",
        PYTHONHASHSEED="2026",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
    )
    if lane == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    failed = []
    warnings = []
    completed = []

    def status(state, job, child=None):
        write(
            out / (lane + "_status.json"),
            dict(
                state=state,
                job=job,
                supervisor=os.getpid(),
                worker=child,
                updated=now(),
                completed=completed,
                total=len(jobs),
                failed=failed,
                warnings=warnings,
            ),
        )

    for job in jobs:
        alias = job.replace("/", "_")
        mark = out / "jobs" / (alias + ".json")
        if mark.exists():
            if not verify(out, mark):
                status("invalid_artifacts", job)
                raise ValueError("Changed output " + job)
            completed.append(job)
            continue
        if lane == "gpu" or job == "references":
            print(now(), "wait for parent", job, flush=True)
            while True:
                state = read(root / "status.json")
                if job == "references" and "rct" in state["completed"]:
                    break
                if lane == "gpu" and state["state"] == "complete" and not state["failed"]:
                    break
                if state["state"] != "running":
                    status("parent_incomplete", job)
                    return 1
                status("waiting_for_parent", job)
                time.sleep(60)
        if spec["supplement"] != code(lane) or sources() != parent["source_sha256"]:
            status("source_change", job)
            raise RuntimeError("Source changed")
        if job == "tables" and failed:
            status("incomplete", job)
            return 1
        for attempt in range(2):
            if mark.exists():
                mark.replace(mark.with_suffix(".previous"))
            print(now(), job, "attempt", attempt + 1, flush=True)
            args2 = [
                sys.executable,
                "-u",
                "-m",
                "scripts.paper_rerun.jobs",
                "--parent",
                str(root),
                "--out",
                str(out),
                "--lane",
                lane,
                "--worker",
                job,
            ]
            with (out / "jobs" / (alias + ".log")).open("a", encoding="utf8") as log:
                child = subprocess.Popen(args2, env=env, stdout=log, stderr=subprocess.STDOUT)
                while child.poll() is None:
                    status("running", job, child.pid)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        continue
            teardown = os.name == "nt" and (child.returncode & 0xFFFFFFFF) == 0xC0000409
            if (child.returncode == 0 or teardown) and verify(out, mark):
                if teardown:
                    warnings.append(job + " native exit after verified writes")
                completed.append(job)
                print(now(), "verified", job, flush=True)
                break
            print(now(), "failure", job, child.returncode, flush=True)
            if attempt == 0:
                time.sleep(10)
        else:
            failed.append(job)
    status("incomplete" if failed else "complete", None)
    return int(bool(failed))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lane", required=True, choices=["cpu", "gpu"])
    p.add_argument("--worker")
    args = p.parse_args()
    if args.worker:
        worker(args.parent, args.out, args.worker)
        return 0
    (args.out / "jobs").mkdir(parents=True, exist_ok=True)
    with (args.out / (args.lane + ".lock")).open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return launch(args)


if __name__ == "__main__":
    raise SystemExit(main())
