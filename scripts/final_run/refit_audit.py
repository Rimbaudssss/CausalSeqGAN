"""Compare the independently fitted and frozen weights with identical CPU random numbers."""

import csv

import numpy as np
import torch

from src.trajectory_cli import dataset
from src.trajectory_training import predict, reload_gen

from .common import BENCHMARK, check_data, read
from .evaluate import point
from .fair import ANCHORS, LAB, OUT, load_data


def run():
    torch.set_num_threads(2)
    rows = []
    for name in ANCHORS:
        data = dataset(name, None, 30)
        assert check_data(data) == check_data(load_data(name))
        src = LAB / "locked" / name / "42"
        dest = OUT / "replay" / name
        meta = read(dest / "checked.json")[0]
        with np.load(BENCHMARK / "datasets" / name / "oracle.npz") as values:
            truth = dict(values)

        def evaluate(folder):
            model = reload_gen(folder, "cpu")
            result = predict(model, data)
            return point(result, truth, 30, {})

        a, b = evaluate(src), evaluate(dest)
        for key, value in a.items():
            rows.append(
                dict(
                    dataset=name,
                    seed=42,
                    metric=key,
                    archived_weights_cpu=value,
                    refitted_weights_cpu=b[key],
                    delta=b[key] - value,
                    archived_epoch=meta["archived_epoch"],
                    refit_epoch=meta["refit_epoch"],
                    gpu_max_element_diff=meta["refit_max"],
                )
            )
    assert len(rows) == 14
    target = OUT.parent / "refit_check.csv"
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(target, max(abs(row["delta"]) for row in rows))


if __name__ == "__main__":
    run()
