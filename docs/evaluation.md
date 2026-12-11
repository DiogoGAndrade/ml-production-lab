# Evaluation protocol

Written and committed before any model was fitted to the real dataset. Settings
live in [`configs/training.toml`](../configs/training.toml).

## Task

Binary classification of `machine_failure` from the operating conditions in the
same record: `type`, `air_temperature_k`, `process_temperature_k`,
`rotational_speed_rpm`, `torque_nm`, `tool_wear_min`.

This is **not** failure forecasting. A row holds no time stamp and no later
outcome, so no prediction horizon exists.

## Excluded columns

`udi`, `product_id` (identifiers) and `twf`, `hdf`, `pwf`, `osf`, `rnf`
(flags that describe the outcome). Inputs are chosen by an allow-list.

## Partitions

Row order is strongly autocorrelated for the temperature columns, so rows are
grouped into contiguous blocks of 100 and whole blocks are assigned to one
partition, stratified by failure count (`StratifiedGroupKFold`, 5 folds, fixed
seed): one fold is the locked test set, one is validation, three are training.

Row identifiers are not treated as time. No partition is a temporal holdout.

## Candidates

Prevalence (dummy) baseline, logistic regression, random forest, histogram
gradient boosting. Hyperparameters are fixed in the config; there is no search.
No class weighting or resampling, so that probabilities stay interpretable; the
imbalance is handled by the decision threshold.

## Selection and threshold

1. Fit every candidate on the training partition.
2. Choose the family with the highest **validation** average precision (PR AUC).
3. Choose its threshold as the one with the lowest expected cost on
   **validation**, with a missed failure costing 10 and a false alarm costing 1.
4. Only then score the test partition.

The 10:1 ratio is an illustrative assumption, not a measured plant cost. A missed
failure stands for unplanned downtime and damage; a false alarm stands for an
unnecessary inspection. The report also lists thresholds for ratios 1, 5, 20
and 50, computed on validation.

## Reported on test

Average precision, ROC AUC, precision, recall, F1, confusion matrix, Brier score,
calibration table, and 95% intervals from a bootstrap that resamples whole row
blocks. The test partition holds only tens of failures, so intervals are wide.

## Row-order sensitivity (development rows only)

Five-fold cross-validation under three schemes: random rows, blocked, and five
contiguous segments. It informs how much to trust the numbers; it does not change
the selected model.

## What these numbers cannot show

The data is synthetic and its failures follow published rules. Good scores show
that a model recovered those rules from samples. They say nothing about
performance on real industrial machines.
