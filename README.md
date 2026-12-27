# CausalSeqGAN

CausalSeqGAN predicts binary student responses using a filtered learner state,
item-linked memory and a conditional discriminator. Recorded assignments inform
the state during observational prediction. Under an externally imposed policy,
the model updates its history from simulated outcomes and the given action.
Item schedules are supplied by the caller. Policy comparisons rank schedules
for a group of learners.

## Installation

Use Python 3.10 or later. From the repository root, create a virtual environment:

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in Bash, then install:

```sh
python -m pip install -e .
python main.py --help
```

The automated checks run on CPU with Python 3.11. For GPU training, install a
CUDA-enabled PyTorch build.

## Quick start

Generate a small IRT dataset and run one training epoch:

```sh
python scripts/make_irt_semi_synth.py --out data/irt_demo.npz --n 256 --seq_len 12 --hmax 11 --seed 42
python main.py --data-npz data/irt_demo.npz --seq_len 12 --epochs 1 --batch_size 32 --device cpu
```

Default training uses 32 epochs, validation joint likelihood and seed 42.
Predictions, weights and input hashes are written to
`checkpoints/trajectories/<dataset>/<seed>/`. Use a fresh `--out_root` for another fit.
A custom archive can supply `train_idx`, `val_idx` and `test_idx` together.
Otherwise, the loader splits by `learner_group` (one row per student if omitted)
using seed 20261225. Named observation datasets use the reconstructed records
and original student splits. Keep binary responses and zero padding.
The `reference` command provides the archived baseline and checkpoint workflows.

## Data

Trajectory datasets are NumPy archives with these arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| `X` | `[N, d_x]` | Static, pre-treatment covariates |
| `A` | `[N, L]` | Integer item codes |
| `T` | `[N, L]` | Two or three ordered action codes starting at zero |
| `Y` | `[N, L]` | Binary outcomes |
| `M` | `[N, L]` | Valid prefix mask, defaults to ones when absent |

Oracle evaluations additionally require `Y_cf`, `Y_policy`, and `policy_names`.
See [data/README.md](data/README.md) for dataset locations and preparation, and
`data/checksums.json` for the benchmark file identities. Data, fitted weights,
and generated results are local assets and are excluded from Git.

`scripts/train_dkt_oracle.py` trains a DKT oracle and `scripts/make_dkt_synth.py`
generates trajectories from its checkpoint. The reference evaluation uses a
specific dataset and oracle checkpoint.

## Evaluation

### DKT-Synth

Train on the first 30 opportunities and evaluate an existing fit by supplying its folder.

```sh
python main.py train --datasets dkt --seed 42
python main.py train --datasets dkt --checkpoint checkpoints/trajectories/dkt/42 --out_root results/replay
```

Training writes held-out predictions and the Brier score. For DKT-Synth,
`estimates.npz` contains the response paths for single-action changes (`pulse`)
and the four fixed schedules (`fixed`). The [reference metrics](benchmarks/)
compare these probabilities with the oracle at 1, 5, 10, 20 and 30 outcomes.
The Early-on and Late-on schedules switch at step 10.

### Budgeted assistance

Generate the three-action IRT cohort with seed 711 and fit CausalSeqGAN.

```sh
python main.py train --datasets multi_0_711 --seed 42
```

The simulator compares early hints, late hints, hints after errors and escalation
to worked examples. Each student has ten units over twenty items. The output
also contains response paths (`budget`) and resource use (`cost`).

### Randomised benchmark

The direct predictor computes each arm's response probability by summing over
the initial latent state, with an empty item memory. Treatment assignment is
external. Separate cross-fitted and statistical estimates are diagnostics only.

```sh
python main.py rct
```

The trial records are required for training. Use `python main.py rct --fit-only`
to stop after generating arm predictions. Scoring also requires the corrected
comparator archive described in [data preparation](data/README.md).
See the [trial protocol](scripts/final_rct/protocol.md) for the selection and
bootstrap procedures. Outputs go to `results/final_20261227/rct/`.

The 118 tasks belong to 76 experiments and six intervention families. Overall
metrics average experiments within sources before averaging sources equally.
RMSE takes the square root within each source. Model seeds share the fixed
participant folds. Their SD measures variation between training runs on those folds.

The randomised evaluation concerns a single choice of treatment arm.
The longitudinal policy outcomes have simulator references.

### Paper evaluation

The [skill simulation](scripts/final_external/protocol.md) generates its own
cohorts, fits the comparators and seals predictions before computing policy
values. Run a small check on CPU or the full six-cohort evaluation on CUDA.

```sh
python -m scripts.final_external.run --smoke --device cpu
python -m scripts.final_external.run --device cuda
```

The [selection sensitivity analysis](scripts/final_run/protocol.md) replays
a frozen experiment. The command `python -m scripts.final_run.fair` requires
the original benchmark and comparator archives in `results/revision/` and the
locked training archive in `test/causal_lab_20261226/locked/`. These local
artifacts are excluded from Git. The `scripts/revision` and `scripts/paper_rerun`
directories contain data preparation and reference evaluation procedures.

## Python API

```python
from src.model import CausalSeqGAN

model = CausalSeqGAN(dx=8, items=50, actions=3)
```

See `src/model/trajectory.py` for filtering and simulation and
`src/trajectory_training.py` for training and paired policy rollouts.

## Repository layout

```text
src/          model, training, data, baselines, and evaluation
scripts/      data preparation and benchmark commands
configs/      fixed benchmark configuration
data/         dataset instructions and checksums; local data are ignored
checkpoints/  local fitted weights and run manifests
results/      generated predictions, metrics, and tables
tests/        model and evaluation checks
```

Run the checks with:

```sh
python -m unittest discover -s tests -v
```

## License

The code is distributed under the [MIT License](LICENSE). Dataset access,
redistribution, and use remain subject to the respective data providers' terms.
