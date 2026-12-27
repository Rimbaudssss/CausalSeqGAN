"""Run the registered jobs sequentially. Each successful job has a committed marker."""

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write(path, payload):
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, path)


def schedule(cfg):
    seeds = cfg["data_seeds"]
    if cfg.get("smoke"):
        return ["multi_0_711", "dkt", "observations", "oulad", "summary"]
    primary = [f"multi_0_{s}" for s in seeds]
    stress = [f"multi_{c}_{s}" for c in cfg["confounding"] if c for s in seeds]
    return [
        "observations",
        primary[0],
        "rct",
        "longitudinal",
        "dkt",
        *primary[1:],
        *cfg["obs"],
        *[f"binary_0_{s}" for s in seeds],
        *stress,
        *[f"visible_2_{s}" for s in seeds],
        "summary",
    ]


def sources():
    paths = [Path(p) for p in ("configs/revision.json", "configs/rct.json", "scripts/__init__.py")]
    for root, pattern in [
        ("src", "**/*.py"),
        ("scripts/revision", "*.py"),
        ("scripts/revision", "*.md"),
        ("tests", "test_revision*.py"),
    ]:
        paths.extend(Path(root).glob(pattern))
    return {
        p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
        if p.is_file()
    }


def register(args):
    root = args.out
    cfg = json.loads(Path("configs/revision.json").read_text(encoding="utf8"))
    if args.smoke:
        cfg.update(
            train=1024,
            validation=128,
            test=128,
            model_seeds=[42],
            data_seeds=[711],
            draws=1,
            student_bootstrap=20,
            smoke=True,
        )
        cfg["history_reference"]["epochs"] = 1
    jobs = schedule(cfg)
    manifest = dict(
        config=cfg,
        device=args.device,
        jobs=jobs,
        source_sha256=sources(),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    source = Path("results/revision/prepared/vocabulary.csv")
    if source.exists() and "VOCABULARY_OSF_CSV" not in os.environ:
        manifest["vocabulary_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    path = root / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf8"))
        if manifest != old:
            raise RuntimeError(
                "Config, code or protocol changed. Start in a new results directory."
            )
    else:
        with zipfile.ZipFile(root / "source.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for item in manifest["source_sha256"]:
                archive.write(item)
        write(path, manifest)
        with (root / "environment.txt").open("w", encoding="utf8") as f:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    return manifest


def verify(root, mark):
    if not mark.is_file():
        return False
    expected = json.loads(mark.read_text(encoding="utf8")).get("artifacts", {})
    if not expected:
        return False
    for path, digest in expected.items():
        file = root / path
        if not file.is_file():
            return False
        h = hashlib.sha256()
        with file.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != digest:
            return False
    return True


def launch(root, manifest):
    jobs = manifest["jobs"]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="3",
        PYTHONUTF8="1",
        PYTHONHASHSEED="2026",
        PYTHONUNBUFFERED="1",
    )
    if manifest.get("vocabulary_sha256"):
        source = Path("results/revision/prepared/vocabulary.csv")
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["vocabulary_sha256"]:
            raise RuntimeError("Vocabulary input changed")
        env["VOCABULARY_OSF_CSV"] = str(source.resolve())
    (root / "jobs").mkdir(exist_ok=True)
    failures = []
    warnings = []

    def status(state, job=None, child=None):
        write(
            root / "status.json",
            dict(
                updated=now(),
                state=state,
                supervisor=os.getpid(),
                worker=child,
                current=job,
                completed=[j for j in jobs if (root / "jobs" / (j + ".json")).is_file()],
                total_jobs=len(jobs),
                failed=failures,
                warnings=warnings,
            ),
        )

    for job in jobs:
        mark = root / "jobs" / (job + ".json")
        if mark.exists() and job != "summary":
            if not verify(root, mark):
                status("invalid_artifacts", job)
                raise RuntimeError(f"Artifact verification failed for {job}")
            continue
        if sources() != manifest["source_sha256"]:
            status("source_change", job)
            raise RuntimeError("Source no longer matches the archived experiment")
        if shutil.disk_usage(root).free < 10 * (1024**3):
            status("low_disk", job)
            raise RuntimeError("Less than 10 GiB free")
        logfile = root / "jobs" / (job + ".log")
        print(now(), job, "starting", flush=True)
        for attempt in range(2):
            if mark.is_file():
                mark.replace(mark.with_suffix(".previous"))
            with logfile.open("a", encoding="utf8") as f:
                cmd = [sys.executable, "-u", "-m", "scripts.revision.worker", str(root), job]
                child = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
                while child.poll() is None:
                    status("running", job, child.pid)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        continue
            # Accept a teardown failure only after the worker's final device sync, full grid
            # check, atomic completion marker, and independent verification of every artifact.
            teardown = os.name == "nt" and (child.returncode & 0xFFFFFFFF) == 0xC0000409
            if (child.returncode == 0 or teardown) and verify(root, mark):
                if teardown:
                    warnings.append(
                        job + ": Windows native teardown 0xc0000409 after completed writes"
                    )
                    print(now(), warnings[-1], flush=True)
                print(now(), job, "completed", flush=True)
                break
            print(now(), job, "failed", child.returncode, "attempt", attempt + 1, flush=True)
            if attempt == 0:
                time.sleep(10)
        else:
            failures.append(job)
    status("incomplete" if failures else "complete")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "supervisor.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return launch(args.out, register(args))


if __name__ == "__main__":
    raise SystemExit(main())
