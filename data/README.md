# Data preparation

Data files are local inputs and are excluded from the code distribution.
Acquire each source under its provider's terms. The repository's MIT license
covers its code, not the source datasets.

## Trajectory datasets

The default CLI reads `dkt` from `data/dkt_synth.npz`. The older names
`dkt_synth` and `irt_synth` refer to this same DKT file.

Dynamic IRT cohorts are generated from `configs/revision.json`. Combine
`binary_0`, `multi_0`, `multi_0.5`, `multi_1`, `multi_2` or `visible_2` with
a cohort seed (711, 712 or 713), for example `multi_0_711`. The CLI uses
30 positions and the configured student split. Simulation targets are
excluded from the training data.

Each archive contains `X`, `A`, `T`, and `Y`, with an optional valid-step mask
`M`. `X` is `[N, d_x]`; sequence arrays share `[N, L]` as their first two
dimensions. Integer contexts and treatments use `[N, L]`, while continuous
inputs use `[N, L, d]`. `Y` contains binary outcomes. `M` is `[N, L]` with
ones for valid steps. Context and treatment indices must be nonnegative.

Use `--data-npz path/to/dataset.npz` for custom arrays. The trajectory CLI
expects scalar item codes, action codes and binary outcomes at each step.

### Observational records

Place the source files under `data/raw/` using the paths in
[observations.py](../scripts/revision/observations.py). Prepare the student
splits and temporally ordered targets before training.

```sh
python -m scripts.revision.observations --raw data/raw --out results/revision/run_20261225_175257/observations --prepare-only
python main.py train --datasets assist09,statics,oulad
```

ASSIST09 uses the next distinct original question, Statics2011 the next
ordered step and OULAD a subsequent submission window. Omit `--prepare-only`
to also compute behaviour coverage. See the
[observation protocol](../scripts/revision/observations_protocol.md).
The prepared files under `data/` listed in `src/config.py` belong to the
`reference` command.

### DKT-Synth

The evaluation additionally requires these oracle arrays:

- `Y_cf`: `[N, L, 2, H+1]`, probabilities after a single-time treatment change.
- `Y_policy`: `[N, 4, L]`, probabilities under the four fixed policy paths.
- `policy_names`: the corresponding policy names.

The reference dataset has SHA-256:

```text
f42321616e26f02a8c9637f02ea08e38ef5bf1f82539413f561e710fd3c49652
```

`checksums.json` records file identities. The benchmark evaluates the first
30 outcomes of the reference dataset; the oracle policies retain their switch
at step 10.

To prepare a new dataset from processed ASSIST09 inputs, train an oracle and
generate trajectories with its checkpoint:

```sh
python scripts/train_dkt_oracle.py --data_npz data/assist09.npz --out checkpoints/dkt_oracle.pt --seed 0 --device cuda
python scripts/make_dkt_synth.py --oracle_path checkpoints/dkt_oracle.pt --out data/dkt_generated.npz --n 20000 --seq_len 50 --with_oracle --oracle_use_cfg --hmax 29 --cf_t0_list 0,5,10 --seed 0 --device cuda
```

This creates a new dataset. Exact reference reproduction requires the matching
oracle weights, data checksum, training settings, and generator checkpoints.

## Randomised benchmark

`src/data_rct.py` reads these files:

| Source | Required path relative to `data/rct/` |
| --- | --- |
| ASSISTments RCT88/89 | `assistments_rct88/processed_experiment_data.csv` |
| ASSISTments LAS2016 | `assistments_las2016/ThisOne.csv` |
| ASSISTments Study2 | `assistments_abtest_study2/Study2 11 New Experiments/TreatmentAssignment_Covariate_Outcome_Study2.csv` |

The RCT88/89 inputs derive from
[Exploring Common Trends in Online Educational Experiments](https://doi.org/10.17605/osf.io/59shv)
and its [expansion](https://doi.org/10.17605/osf.io/m2jqe).
The source project's documentation links the
[ASSISTments data license](https://osf.io/s7ufj).
LAS2016 and Study2 require their respective original ASSISTments distributions;
this repository does not provide replacement download files.

The loaders preserve participant IDs for disjoint splitting, treatment
assignments, outcomes, experiment identifiers, and available pre-treatment
covariates. See their required-column checks in `src/data_rct.py` before
substituting a source file. The fixed benchmark retains 118 binary treatment
tasks from 76 experiments across the three sources.

The direct trial evaluation excludes contradictory assignments and uses
98,113 student-task records. It scores the 10 comparators from the verified
archive at `results/revision/audit_20261226/rct/corrected/training_cutoff/`.
That directory includes `complete.json`, `fold_predictions.csv`, `mapping.csv`,
`metrics.csv` and the other files verified by its manifest. The score-only
inputs are unnecessary for `python main.py rct --fit-only`. Public CSVs in
`benchmarks/rct/` contain aggregate metrics only.
