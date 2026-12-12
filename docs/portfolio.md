# ML Production Lab: portfolio summary

**From model development to production monitoring.** A machine-learning system built
end to end on one laptop, with the parts that usually get skipped: a verified data
contract, a model registry, monitoring with delayed labels, and a conservative,
tested process for replacing a model.

Everything runs on synthetic data (UCI AI4I 2020). Drift is simulated. None of it is
evidence about real machines.

- Code: the public repository's [README](../README.md)
- Live demo: https://ml-production-lab.dcsgandrade.workers.dev (a static replay; no backend)

## Architecture

```mermaid
flowchart LR
    UCI[(UCI archive)] -->|SHA-256 check| ING[ingest + schema check]
    ING --> TRAIN[train, select, threshold]
    TRAIN --> REG[(registry in SQLite<br/>+ artifacts/models)]
    REG --> API[FastAPI on 127.0.0.1]
    API --> LOG[(prediction log)]
    LOG --> SUM[live monitoring summary]
    BATCH[CSV batch or simulation] --> MON[batch monitoring]
    REG --> MON
    MON -.a person decides.-> RT[retraining request]
    RT --> CAND[candidate + fixed criteria]
    CAND -->|approved, then a separate promote| REG
    REG --> EXP[export] --> SITE[static dashboard]
```

More in [architecture](architecture.md).

## Model evaluation

10,000 synthetic observations, 339 failure labels (3.39%). Rows are grouped in blocks
because file order carries temperature. The test set is 2,000 rows with 60 failures,
used for reporting only: models and the alert threshold were chosen on validation
rows.

| Model | PR AUC | Recall |
|---|---|---|
| Prevalence only | 0.030 | 0.00 |
| Logistic regression | 0.502 | 0.68 |
| Random forest | 0.730 | 0.87 |
| **Histogram gradient boosting** | **0.823** | **0.78** |

Gradient boosting also has ROC AUC 0.970. With 60 test failures the intervals are
wide (PR AUC 95% interval 0.69 to 0.89). The test rows come from the same synthetic
process as training, so this is not a measure of deployment performance.

## API and container testing

- 156 automated tests on generated data, run locally on Windows (Python 3.11.9) and
  in GitHub Actions on Linux, plus Ruff checks.
- A request contract with unknown fields refused, a 1,000-row batch limit, a 2 MB body
  limit and request IDs; logs never contain readings.
- Single-client median latency about 15.8 ms on a laptop (p99 34.4 ms), recorded in
  one run. One earlier run stalled for up to 48 seconds on a few requests; the cause
  was not found and the rerun was clean.
- CI builds the container image, starts it and requests one prediction. The compose
  file has never been run.

## Monitoring scenarios

Simulated, 100 repetitions of 2,000 rows each, with alert criteria fixed before the
evaluation.

- **Stable conditions:** performance alerts fired on 3% of runs (false alarms).
- **Covariate drift** (ambient +2 K): feature drift flagged on every run; recall fell
  from 0.83 to 0.63.
- **Conditional rule change:** only the performance monitor sees it, and only once
  labels arrive.
- **Delayed labels:** failures are confirmed one step after scoring, healthy runs
  three steps after; the first performance alert came at step 6, with the shift
  starting at step 3.

## Promotion and rollback

A retraining request trains a candidate and judges it against the incumbent on new
labelled data and on the original validation data. Approval promotes nothing: a
person promotes, and a rejected candidate can never be promoted. Rollback restores
the previous model.

In the recorded demonstration the stable-condition candidate was approved, promoted
and rolled back; the three candidates trained on changed conditions were rejected
because they lost recall or cost on the original data. The guards on original data
were added after the first demonstration had been seen (it approved three of four);
that outcome is kept in the repository and nothing was loosened afterwards to make an
adaptation pass.

## Limitations

- Synthetic data whose failures follow published rules.
- No real-world predictive-maintenance effectiveness, failure-time horizon or
  service-level claim; no real drift observed.
- A persistent change in operating conditions cannot be adapted to under the current
  guards. Mixed-reference threshold calibration is future work.
- Not a hosted inference service; the dashboard is a recording.

## Screenshots

![Simulator](screenshots/simulator-desktop-light.jpg)
![Candidate decisions](screenshots/candidates-desktop-light.jpg)
![Drift, dark mode](screenshots/drift-desktop-dark.jpg)
![Phone, dark mode](screenshots/overview-mobile-dark.jpg)
