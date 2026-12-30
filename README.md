# ML Production Lab

[![CI](https://github.com/DiogoGAndrade/ml-production-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DiogoGAndrade/ml-production-lab/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-5c5a54)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-5c5a54)

From model development to production monitoring, end to end on one laptop.

**[Recorded demo](https://ml-production-lab.dcsgandrade.workers.dev)** · [Case study](https://diogo-andrade-portfolio.dcsgandrade.workers.dev/projects/ml-production-lab/) · [Architecture](docs/architecture.md)

| | |
|---|---|
| **Problem** | A model that scores well once still has to be served, watched and replaced safely. |
| **Solution** | Verified data, a model registry, an HTTP API, four kinds of monitoring, and retraining that a person must approve. |
| **Result** | PR AUC of 0.823 on 2,000 held-out rows, against 0.030 for the prevalence baseline. CI builds the container and calls the API. |
| **Data** | **Synthetic** (UCI AI4I 2020). All drift is simulated. |

The demo is a static, recorded replay of
local runs. It is not a hosted service: no server, model registry or database stands
behind it. Only the prediction simulator computes anything, in your browser.
The FastAPI service runs on your own machine ([Run it](#run-it)).

![Prediction simulator](docs/screenshots/simulator-desktop-light.jpg)

> The data is synthetic (UCI AI4I 2020) and its failures follow published rules.
> Every change of operating conditions is simulated. Nothing here is evidence of
> performance on real machines, and a risk estimate is not a real-world
> probability of failure.

**What this project does not claim:** real-world predictive-maintenance
effectiveness; that a failure will happen within any stated time; performance on
industrial equipment; any service-level guarantee; drift observed in real
operation (all drift here is simulated); or a continuously hosted inference
service.

## Run it

Needs Python 3.11 and Git (3.12 is allowed but untested). The first command that needs data downloads
about 0.5 MB from UCI. No account, key or paid service is used.

Windows PowerShell, from the repository folder:

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.lock
```

```powershell
.venv\Scripts\python.exe -m pip install --no-deps -e .
```

```powershell
.venv\Scripts\python.exe -m ml_production_lab bootstrap
```

```powershell
.venv\Scripts\python.exe -m ml_production_lab serve
```

In a second terminal:

```powershell
.venv\Scripts\python.exe scripts\smoke_requests.py
```

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/predictions -ContentType application/json -Body '{"type":"L","air_temperature_k":300.1,"process_temperature_k":310.2,"rotational_speed_rpm":1300,"torque_nm":65,"tool_wear_min":215}'
```

The API documentation is at http://127.0.0.1:8000/docs. On Linux or macOS use
`.venv/bin/python`.

## Monitoring, retraining and the dashboard

```powershell
.venv\Scripts\python.exe -m ml_production_lab scenarios
```

```powershell
.venv\Scripts\python.exe -m ml_production_lab retrain demo
```

```powershell
.venv\Scripts\python.exe scripts\load_test.py
```

The load test needs the server running. `export` needs `scenarios` and
`retrain demo` to have run for the active model, and includes the load test if
there is one:

```powershell
.venv\Scripts\python.exe -m ml_production_lab export
```

```powershell
.venv\Scripts\python.exe -m http.server 8123 --bind 127.0.0.1 --directory site
```

Then open http://127.0.0.1:8123. The page replays recorded results and computes
predictions in the browser; it has no backend.

Other commands: `ingest`, `train`, `labels`, `monitor`,
`retrain request|evaluate|promote`, `registry list|history|promote|reject|rollback`.
Add `--help` to any of them.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
```

```powershell
.venv\Scripts\python.exe -m ruff check .
```

Tests use generated data and need no download. Two tests compare the browser
model with Python (one on freshly trained data, one on the fixed inputs saved with
the dashboard) and are skipped without Node.js.

### What has been run, and where

| Check | Where | Data | State |
|---|---|---|---|
| `pytest` and `ruff` | developer laptop, Windows, Python 3.11.9 | generated fixtures | passes |
| `pytest` and `ruff` | GitHub Actions, Linux, Python 3.11 | generated fixtures | passes |
| Image build, readiness check, one prediction | GitHub Actions `container` job | real UCI data (downloaded and hash-checked during the build) | passed |
| `docker compose up` | nowhere | none | **never run** |
| Training, scenarios, retraining, dashboard data | developer laptop; reproduced in a fresh clone | real UCI data | recorded in `docs/results/` |
| Load test | developer laptop, one run | real UCI data | recorded, see below |

The image and the compose file were never run on the developer laptop, which has
no Docker. [Release audit](docs/release_audit.md) lists what was checked before
publication.

## Results

Selected model: histogram gradient boosting, alert threshold 0.224 (a missed
failure costed at 10 false alarms, an assumption). The test rows are 20 blocks of
100 rows that no choice was made on: 2000 rows, 60 failures.

| Model | PR AUC | ROC AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| Prevalence only | 0.030 | 0.500 | 0.00 | 0.00 | 0.00 | 0.0291 |
| Logistic regression | 0.502 | 0.914 | 0.35 | 0.68 | 0.46 | 0.0209 |
| Random forest | 0.730 | 0.950 | 0.39 | 0.87 | 0.54 | 0.0151 |
| **Gradient boosting** | **0.823** | **0.970** | **0.59** | **0.78** | **0.68** | **0.0106** |

Gradient boosting, 95% intervals: PR AUC 0.69 to 0.89, precision 0.41 to 0.77,
recall 0.62 to 0.87. Confusion matrix: 1908 true negatives, 32 false alarms,
13 missed failures, 47 caught.

Rows are grouped because file order carries temperature; this is not a holdout in
time. See [evaluation protocol](docs/evaluation.md).

Local latency, client and server on one laptop (16 logical CPUs, Windows):

| Load | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| Single, 1 client | 15.8 ms | 26.6 ms | 34.4 ms | 57 requests/s |
| Single, 16 clients | 266 ms | 321 ms | 363 ms | 60 requests/s |
| Batch of 100, 1 client | 17.7 ms | 26.6 ms | 33.9 ms | 5,244 rows/s |

This is not a capacity figure, and runs differ: a later run from a fresh clone was
faster (single p50 14.2 ms, 89 requests/s with 16 clients). One earlier run hit a 30-second client timeout
while the server stalled for up to 48 seconds on a few requests; the cause was
not established, and the rerun was clean.

## Container

`docker compose up --build` should serve the API on 127.0.0.1:8000. **The compose
file has never been run.** Docker is not installed on the development machine.
The `container` job in `.github/workflows/ci.yml` builds the image, starts it with
`docker run` and calls it; that passed. It does not exercise `compose.yaml`, so
treat the compose file as untested.

The image listens on 0.0.0.0 inside the container, and the compose file publishes
the port on 127.0.0.1 only. The native `serve` command binds 127.0.0.1.

## Limitations

- Synthetic data with mostly rule-generated failures.
- Sensitive to ambient temperature: +2 K cuts simulated recall from 0.83 to 0.63.
- Range warnings check one input at a time, not unusual combinations.
- Promotion is conservative: a candidate that adapts to new conditions but loses
  recall or cost on the original data is rejected, and there is no override
  ([details](docs/monitoring.md#retraining)).
- No authentication; keep the server on localhost.
- The prediction log has no retention limit.
- Promotion checks run against the model that is active when the candidate is
  evaluated, not when the request was filed.

## Future work

Not done, and not claimed: setting a candidate's alert threshold on a mix of old
and new rows (the current guards reject candidates whose threshold was tuned on new
data alone), and a way to adapt to a persistent new operating regime. The
guards on original data were added after the first demonstration had been seen;
see [monitoring](docs/monitoring.md#how-the-guards-on-original-data-came-to-exist).
No threshold or rule has been changed to make an adaptation scenario pass.

## Documentation

[Architecture](docs/architecture.md) ·
[Data provenance](docs/data_provenance.md) ·
[Evaluation protocol](docs/evaluation.md) ·
[Monitoring and retraining](docs/monitoring.md) ·
[Release audit](docs/release_audit.md) ·
[Portfolio summary](docs/portfolio.md)

## Licence

The original code in this repository is released under the [MIT licence](LICENSE),
copyright Diogo Andrade.

The dataset is separate: *AI4I 2020 Predictive Maintenance Dataset* by Stephan
Matzka, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode),
DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C). It is not stored here.
Results, histograms and the exported model derived from it keep that attribution
and are not covered by the MIT licence ([details](docs/data_provenance.md#source)).
Dependency licences are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
