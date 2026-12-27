# Single-decision randomized benchmark

## Target and estimators

The primary estimator is the CausalSeqGAN response generator under a fixed action, labelled `csg_direct`. For each task and held-out fold, average each of its two predicted potential-outcome probabilities over the same held-out participants. The reported effect is their difference. There is no postprocessing of the estimated contrast, no shrinkage and no selection using holdout results. The two other estimators below are separate diagnostics and cannot replace the primary estimator based on performance.

Randomized arm assignment provides no evidence about a learner's latent state. Use the shared generator at time zero with empty memory, the same pre-intervention covariates in both arms, task identity as the item, and action 0 or 1. Marginalize exactly over the 11 initial latent states instead of using Monte Carlo draws. Verify this calculation against the shared interventional simulator for both actions. At this horizon the memory and state transition have no opportunity to affect the prediction. This experiment evaluates single-decision effects only.

## Sample and isolation

Reuse the original three-source eligibility rules, source-specific participant partitions and training-cutoff endpoint. Check the three archived assignment digests. Remove both arms of every contradictory participant-task pair after fixing the split, 8 RCT88 rows and 2 Study2 rows in total. The target is 98,113 records in 118 tasks from 76 experiments, evaluated once per seed. Treat Multiple Choice vs. Fill-In as response format. The six family counts are 32, 26, 21, 18, 13 and 8.

For RCT88, compare the supplied normalized learning score to its mean in the fitting-task data using a strict greater-than inequality. Use assignment completion as supplied for completion outcomes in all sources. Use only prior covariates, transformed on the fitting partition and clipped at 8 after standardization. Holdout treatment and outcomes are excluded from all estimation inputs. Verify input isolation with outer-fold perturbations. Save only aggregate predictions, training metadata and weights.

## Training

Fix three model seeds 42, 43, 44. For each source, train on two folds for each outer holdout. No pooling across sources. Give experiments equal mass and within each experiment equal mass to tasks and then arms. Scale weights to unit mean over the training partition and use weighted likelihood and weighted adversarial losses. Use the generator's original conditional least-squares critic with weight 0.15. Retain 32 epochs, 1024 batch size including the final batch, AdamW with initial generator rate 0.025, cosine schedule with 5% floor, generator weight decay 0.025, gradient clipping at 2 and critic rate 0.007. Take the last epoch for every fit. No validation-driven choice. CPU with two threads. Train 27 primary and 27 diagnostic networks.

## Independent diagnostic estimators

For each of the two training folds of an outer split, train an independent instance on that fold alone with the same hyperparameters. Its training cutoff and covariate transform use only its fitting fold. Compute a prognostic score g by averaging both predicted risks. For each task in the other inner fold compute residuals Y−g with the outer-training endpoint definition. Combine the two residual differences in means with weights proportional to inner validation counts. Compute the variance by summing squared weights times the sum of within-arm residual variances divided by arm counts. Floor each arm variance at 1/[4(n+1)]. Combine the training outcome mean with the analogously weighted shift of mean g from validation to target covariates.

As in the earlier cross-fitting diagnostic, apply a zero-centered mixture of normal random effects with SDs 0, .02, .05, .10, .20, .40. Fit within source by 64 EM steps with experiment-balanced weights and one pseudo-observation per component. Fit each family by another 64 EM steps with 12 pseudo-observations distributed according to the source fit. Use the training-only posterior mean contrast. Project its implied pooled risk onto the feasible interval preserving the contrast, clipping any impossible contrast to [−1,1]. Label this diagnostic `csg_crossfit`. Repeating with g=0 gives `no_neural`. The two diagnostic fits isolate the prognostic score contribution. Never report either diagnostic as the direct network.

## Inference

Seal the three estimators' arm forecasts before scoring against holdouts. Only after sealing, join existing corrected training-cutoff predictions by source, task and fold, verifying both arms' reference means and train/evaluation counts. Use the ten original baseline methods in rankings. The previous pipeline and its controls are separate. Confirm archived means and SDs independently for all overall and family cells.

Main outcome ATE MAE. Secondary outcomes ATE RMSE, absolute error of predicted value of the chosen arm and regret relative to the better empirical holdout arm. Ties select treatment. Compute fold errors, weight by held-out task counts within tasks, average tasks within experiments, then experiments within sources. Take the RMSE square root within each source before equal-source averaging. For each family, average tasks within experiments and experiments across that family, then take the RMSE root. Report sample SD across model seeds, not participant splits. Produce 10,000 paired experiment bootstrap draws with seed 20261225, stratifying overall estimates by source. Include simultaneous max-statistic intervals for the 40 overall pre-specified baseline comparisons, a crossed participant and experiment sensitivity analysis and a separate paired contrast of the two diagnostic estimators. Family comparisons are exploratory. Intervals condition on fitted predictions. Reanalysis of an existing benchmark is not external validation.

From the repository root, run `.venv/Scripts/python.exe -B -u -m scripts.final_rct.run`. Repeating the command validates and resumes completed fits. The output directory is `results/final_20261227/rct`. Only the root `complete.json` indicates successful scoring and verification.

