# Reference results

The CSVs report aggregate metrics and results for training seeds 42, 43 and 44.
Within a cohort, training SD is the sample standard deviation on fixed student splits.
The model identifier `scm_causal` denotes CausalSeqGAN throughout.

## Budgeted policies

`irt/` covers three dynamic IRT cohorts with no hidden assignment bias.
`skills/` covers six cohorts with skill acquisition and forgetting. The order
of item difficulty changes across the two groups of three skill cohorts.
Each policy allocates up to ten units of assistance over twenty items.

Both directories contain `by_seed.csv`, `summary.csv` and `paired.csv`.
Regret measures the loss in correctness from choosing a policy. Value MAE
averages the absolute errors for all four policies. Deterministic
g-computation has one fit per cohort. The summaries distinguish variation
across cohorts (`data_sd` or `world_sd`) from the root mean square of
within-cohort training SDs (`fit_sd_rms`). Paired differences subtract the
comparator from CausalSeqGAN. Intervals use 1,000 student bootstrap samples
within the same cohorts.

## DKT-Synth

`dkt/summary.csv` gives means and SDs for six methods. `dkt/by_seed.csv` contains
the corresponding seed results. The data checksum, split and evaluation settings
are in `dkt/protocol.json`.

All methods use the same 4,000 test students and 20 draws per student.
The main comparison changes the first action (`t0=0`) and fixes the remaining
actions to the recorded sequence. PEHE and ATE error use each student's mean
effect over K outcomes, with `horizon=K-1`. Additional rows cover interventions
at positions 5 and 10 where the window fits within 30 positions.

Policy evaluation starts at zero. Never Treat, Always Treat, Early-on and
Late-on give two distinct prefixes through K=10 and four thereafter.
Policy errors and regret appear only at `t0=0`. Policy names and prefix counts
on later rows refer to the same comparison at `policy_t0=0`.

## Randomised benchmark

`rct/overall.csv` and `rct/by_seed.csv` cover 118 tasks from 76 experiments.
`rct/families.csv` reports the same methods within six intervention families.
The three sources contribute 98,113 student-task records after removing
conflicting assignments. Each participant belongs to one fold within a source.
Learning outcomes use thresholds fitted on training students.

The reported CausalSeqGAN estimates use the direct arm probabilities
(`csg_direct` in the scoring output). We weight fold errors by held-out counts
within a task, then average tasks within experiments. Overall estimates weight
experiments equally within each source and then average the three sources.
RMSE takes the square root within each source. Family estimates average
experiments within the family before taking the root. Value error compares
the predicted and observed means for the selected arm. Empirical regret
compares that arm with the better observed arm.

`rct/intervals.csv` uses 10,000 experiment bootstrap samples. The
`ci_low` and `ci_high` columns describe individual methods. The `diff`,
`low` and `high` columns describe CausalSeqGAN minus the named method.
Simultaneous intervals cover the 40 overall contrasts. Family intervals
are pointwise.

The additional sign and pooled error columns compare a fold-size-weighted
predicted effect with the difference in pooled arm means for each task.
`sign_accuracy_clear` covers tasks whose pooled 95% Wald interval excludes zero.
`sqrt_source_mean_mse_diagnostic` takes the root after averaging source MSEs.

## Diagnostics

- `diagnostics/ablations.csv` gives each component study fit. The full model
  is labelled `full`. The other rows remove item memory, the assignment
  loading, adversarial training or both latent state loadings.
- `diagnostics/utility.csv` summarises factual and conditional TSTR predictions.
- `diagnostics/support.csv` gives the last supported position for each
  behaviour schedule and weight cap. Positions start at zero. An empty
  horizon means the initial position failed the coverage checks.
- `diagnostics/privacy.csv` compares membership attacks and response
  matches on four simulated cohorts.

## Reproduction

These summaries use frozen predictions. Exact replay requires the matching
archives, including the comparator predictions. The repository excludes
participant records, predictions and trained weights. See the
[training instructions](../README.md) and [data guide](../data/README.md).
