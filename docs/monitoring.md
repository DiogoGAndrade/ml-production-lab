# Monitoring and retraining

All operating changes here are **simulations**. Nothing was observed on a real
machine. Recorded numbers: [`results/scenarios.json`](results/scenarios.json) and
[`results/retraining.json`](results/retraining.json).

## What is watched

| Monitor | Needs labels | Fires when |
|---|---|---|
| Data quality | no | columns change, or more than 1% of rows are missing, impossible or unknown |
| Feature drift | no | numeric: PSI over 0.10 or KS distance over 0.08; `type`: PSI over 0.05 |
| Prediction drift | no | score PSI over 0.10, or the share of alerts moves more than 2 points |
| Performance | yes | recall falls 0.10, or precision 0.15, below the validation values |

Drift verdicts need at least 1000 rows. Performance needs at least 95% of the
window labelled and 30 failures among them. Below those sizes the report says so
instead of giving a verdict. Drift alone is never reported as a loss of
performance.

## How the criteria were chosen

They are in [`configs/monitoring.toml`](../configs/monitoring.toml) and were
committed before any scenario ran.

- PSI 0.10 is the usual "moderate change" convention.
- The KS and alert-share limits were checked against 300 resamples of unchanged
  data (`scripts/calibrate_monitoring.py`). False alerts at 2000 rows: 0% for
  features, 0% for predictions. At 1000 rows: 0% and 2%.
- The performance drops are a judgement call, not derived from data.
- The 1% data-quality limit was added to the file after the first commit of the
  other criteria, and before the scenarios ran.

One simulator fault was found by this calibration and fixed first: it drew air
and process temperature independently, which made unchanged data look drifted
every time. They are now resampled together.

## Scenario results

100 batches of 2000 rows each. Columns show the share of batches that raised the
alert; recall and precision are means. **Bold** marks the monitor the scenario
was designed to trigger.

| Scenario | What changes | Quality | Features | Predictions | Performance | Recall | Precision |
|---|---|---|---|---|---|---|---|
| stable | nothing | 0% | 0% | 0% | 3% | 0.83 | 0.66 |
| covariate_ambient | both temperatures +2 K | 0% | **100%** | 7% | 95% | 0.63 | 0.60 |
| covariate_load | torque +10% | 0% | **100%** | 97% | 0% | 0.88 | 0.72 |
| covariate_subtle | torque +1.5 Nm | 0% | **11%** | 0% | 0% | 0.85 | 0.66 |
| corrupt_values | 3% missing torque, 2% Celsius, 1% unknown type | **100%** | 0% | 0% | 3% | 0.82 | 0.66 |
| corrupt_trace | 0.5% missing torque | **0%** | 0% | 0% | 3% | 0.83 | 0.66 |
| corrupt_schema | torque column renamed | **100%** | 0% | 0% | 0% | not scored | not scored |
| corrupt_units | torque in lbf·ft | 0% | **100%** | 100% | 100% | 0.51 | 0.41 |
| concept_shift | heat-dissipation limit 8.6 → 9.6 K, overstrain limits −20% | 0% | 0% | 0% | **100%** | 0.32 | 0.87 |

### Reading the table

- **False alerts.** On stable data the performance monitor fired in 3% of batches.
- **Missed detections.** The small torque change was caught 11% of the time. The
  0.5% missing values were never flagged, because they sit below the 1% limit.
- **Drift without damage.** The heavier load drifted strongly and recall did not
  fall.
- **Damage with little drift in scores.** The warmer ambient moved the inputs, cut
  recall from 0.83 to 0.63, and moved the score distribution in only 7% of
  batches. The model is sensitive to absolute temperature.
- **Damage with no drift at all.** The rule change (concept shift: the same
  inputs now lead to different outcomes) is visible only through labels.
- **A plausible-looking unit error** passes the range checks. Drift caught it, not
  validation.

## Delayed labels

One simulated run over eight steps. Rules change at step 3. Failures are confirmed
one step after scoring, healthy runs three steps after.

- Scoring only fully labelled batches, the first performance alert is at **step
  6**: three steps late, the price of waiting for labels.
- Scoring whatever labels exist is biased. At steps 1 and 2 every labelled row is a
  failure, so precision reads 1.00. Recall computed this way drifts from 0.86
  down to 0.40 as labels mix. The monitor therefore refuses partly labelled
  windows.

## Retraining

`retrain request`, `retrain evaluate`, `retrain promote`. Evaluation trains a
candidate on the original training rows plus part of the new labelled batch, sets
its threshold on another part, and compares it with the incumbent on the rest of
the batch (neither model fitted it) and on the original validation rows. The
criteria in [`configs/promotion.toml`](../configs/promotion.toml) were committed
before the first retraining run, except for two guards added afterwards (below).
Every check must pass.

Demo on 8000 new rows per case (3200 held out). PR AUC on new rows is incumbent →
candidate; the other columns are measured on the original validation rows.

| Case | Decision | PR AUC, new rows | PR AUC, original | Recall, original | Cost per 1,000, original | Failed checks |
|---|---|---|---|---|---|---|
| stable | approved | 0.817 → 0.853 | 0.770 → 0.814 | 0.831 → 0.831 | 76.5 → 72.5 | none |
| covariate_load | **rejected** | 0.888 → 0.926 | 0.770 → 0.807 | 0.831 → 0.723 | 76.5 → 98.0 | reference recall, reference cost |
| covariate_ambient | **rejected** | 0.660 → 0.820 | 0.770 → 0.773 | 0.831 → 0.769 | 76.5 → 89.0 | reference recall, reference cost |
| concept_shift | **rejected** | 0.721 → 0.951 | 0.770 → 0.675 | 0.831 → 0.923 | 76.5 → 149.5 | reference PR AUC, reference cost |

The approved candidate was promoted and then rolled back, so the demo ends with the
model it started with. The three rejected candidates were never active.

A promoted candidate takes its drift reference from the new batch, and its
performance baseline from its results on the held-out new rows. Drift alerts
therefore go quiet after promotion partly because the point of comparison moved,
not only because the model improved.

### How the guards on original data came to exist

The first version of the criteria checked PR AUC only on the original validation
rows. With it, the first demo approved **three** candidates, including
`covariate_load`, whose recall on the original rows fell from 0.831 to 0.723 and
whose expected cost per 1,000 rose from 76.5 to 98.0, because its threshold had
moved. That outcome was judged wrong, and two guards were added after seeing it:

- recall on the original rows may fall by at most 0.05 (the tolerance of the
  PR AUC guard);
- expected cost on the original rows may rise by at most 10 per 1,000, which is one
  extra missed failure per 1,000 rows.

The numbers follow those two rules rather than the observed results, but they were
not chosen blind. The earlier outcome is recorded in the Git history of
`docs/results/retraining.json`. Candidate models and all other results reproduced
exactly; only the decisions changed.

### What the criteria now do

- **The `stable` approval** is legitimate in this simulation: 3200 extra training
  rows from the same process did improve the model.
- **`concept_shift`** is rejected: the candidate is far better on new rows but
  loses 0.095 PR AUC on the original ones (limit 0.05) and costs 73 more per 1,000.
- **`covariate_load` and `covariate_ambient`** are rejected too, although their
  candidates are clearly better on the new conditions. A lasting change of
  conditions looks the same as a broken candidate to a guard that judges old data,
  and part of the loss is the candidate's threshold, which is set on the new batch
  alone.

So the rules are now conservative: they protect the original behaviour and will
block adaptation to a real, lasting change. There is no override. The registry
refuses to promote a rejected model, and changing that, or the criteria, is a
deliberate change to make and rerun, not something to do for one request. Setting
the threshold on a mix of old and new rows is the obvious next thing to try.

### Future work

Not done here, and not claimed:

1. **Mixed-reference threshold calibration.** Choose a candidate's alert threshold
   on a mix of old and new validation rows instead of the new batch alone, then ask
   whether adapted candidates pass the guards on merit. This must be tried on
   validation data with a new, pre-registered protocol. The criteria in
   `configs/promotion.toml` must not be loosened to make a scenario pass.
2. **Adapting to a persistent new operating regime.** Today a lasting change in
   conditions is indistinguishable, to the guards, from a degraded candidate, and
   no override exists. A real regime change needs a way to retire the old
   reference deliberately, by a person, with its own evidence.
