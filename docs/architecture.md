# Architecture

One Python package, one SQLite file, one folder of model artifacts. There is no
queue, scheduler or separate service.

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

## Modules (`src/ml_production_lab`)

| Module | Job |
|---|---|
| `schema.py`, `validation.py` | The data contract: columns, ranges, categories; dataset and batch checks |
| `data.py` | Download once, verify SHA-256, write the processed CSV and a manifest |
| `features.py` | Allow-list of inputs, leakage guard, preprocessing inside the model pipeline |
| `splits.py` | Deterministic blocked split, autocorrelation |
| `evaluation.py` | Metrics, cost-based threshold, calibration, block bootstrap intervals |
| `training.py` | Fit the four candidates, select on validation, then score the test rows |
| `tracking.py` | One record per run: dataset and code version, settings, metrics, artifact hash, library versions |
| `registry.py` | candidate, active, archived, rejected; promotion and rollback history |
| `inference.py` | Serves the active model and reloads when it changes; range warnings |
| `api/` | HTTP contract, request limits, structured logs |
| `monitoring/` | Drift, performance with labels, prediction log, batch report, scenarios |
| `retraining.py` | Request, evaluate, approve or reject, promote |
| `simulation.py` | The documented failure rules and a generator for scenarios |
| `site_export.py` | Writes the dashboard's data from recorded runs |
| `pipeline.py`, `cli.py` | The steps above as commands |

## Decisions

**SQLite and files instead of MLflow.** The records needed are small and are read
by this project only. MLflow would add a large dependency tree on a machine with
little free disk. `tracking.py` fails a run that lacks a required field.

**One artifact per model.** A joblib file holds the preprocessing and estimator
pipeline, the threshold, and the reference data that drift is measured against.
The registry stores its SHA-256 and refuses to load a file that changed or that
sits outside `artifacts/models`. The API accepts no model uploads and has no
endpoint that deserialises client data into objects. Joblib files can run code
when loaded, so anyone able to write both the database and the model folder can
still run code. That is a local trust boundary, not a defence against a hostile
machine.

**One active model.** A unique index in the database allows one row with status
`active`. Rollback walks the promotion history backwards.

**Monitoring never acts.** An alert is information. Retraining starts when someone
asks for it, and an approved candidate still needs `retrain promote`.

**The dashboard has no backend.** It replays recorded results and runs the served
model's trees in JavaScript. A test compares the JavaScript and Python outputs.
It reads private attributes of scikit-learn's histogram gradient boosting, so
`export` works only when that family is served and may need changes after a
scikit-learn upgrade.

## API

| Method and path | Returns |
|---|---|
| `GET /v1/health` | process is up |
| `GET /v1/ready` | a model is loaded (503 if not) |
| `GET /v1/model` | active model, threshold, inputs, validation metrics |
| `POST /v1/predictions` | one risk estimate |
| `POST /v1/predictions/batch` | 1 to 1000 estimates |
| `GET /v1/monitoring/summary?window=N` | drift, rejected requests, performance if labelled |

Interactive documentation is at `/docs` while the server runs.

Requests are strict: unknown fields, missing fields, wrong types, unknown
categories and impossible values get 422, and the response does not echo the
input. Bodies over 2 MB get 413, bodies without a length get 411. Every response
carries `X-Request-ID`. Logs are one JSON object per line and hold no readings.

The prediction log in SQLite does hold readings and scores, because drift and
delayed labels need them. It has no retention limit.

## Not covered

No authentication, rate limiting or TLS: the server is meant for localhost. One
process, one SQLite writer: not built for horizontal scaling.
