"""Launch or resume the three-source randomized evaluation."""

import argparse
import json
import os
import traceback

for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit-only", action="store_true", help="Stop after sealing aggregate predictions"
    )
    args = parser.parse_args()
    import torch
    from threadpoolctl import threadpool_limits

    from . import diagnostics, train
    from .train import BASE, rct, status

    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    BASE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    try:
        with threadpool_limits(limits=2):
            status("loading")
            data, splits, files = train.sources()
            train.run(data, splits, files)
            diagnostics.seal(data)
            if args.fit_only:
                status("sealed", completed=54, total=54)
                return
            status("isolating", completed=54, total=54)
            from . import evaluate

            evaluate.run(data)
            checks = json.loads((BASE / "complete.json").read_text())["checksums"]
            assert all(rct.digest(BASE / name) == digest for name, digest in checks.items())
            status("done", completed=54, total=54)
    except Exception:
        status("failed", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
