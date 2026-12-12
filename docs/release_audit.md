# Release audit

Done on 2026-12-11 before the first public release. The scope was correctness and
security defects only: no new experiments, models or infrastructure.

## What was checked

| Area | Result |
|---|---|
| Data validation and leakage | Dataset checked against a schema and a pinned SHA-256. Inputs come from an allow-list; failure-mode flags and identifiers are refused as features. No change needed. |
| Dataset and model fingerprints | The archive hash is pinned. Each model's SHA-256 is stored in the registry and verified on load. See defect 1. |
| Reproducible training | Fixed seeds and deterministic blocked folds. A fresh clone reproduced the recorded numbers exactly; only random model IDs and timestamps differ. |
| Registry integrity | One active model by a unique index; transactions are `BEGIN IMMEDIATE`. No change needed. |
| Atomic promotion | A crash between the registry switch and the request update left a request stuck. See defect 2. |
| Rejected candidates | A rejected model can never be promoted, and there is no override. No change needed. |
| Rollback | Walks the promotion history backwards; tested. No change needed. |
| Trusted artifact loading | Models load only through `Registry`, from inside `artifacts/models`, after a hash check. No upload or deserialisation endpoint exists. See defect 1. |
| API validation and limits | Strict request schema (unknown fields refused), 1 to 1000 rows per batch, 2 MB body limit, no input echoed in 422 responses. No change needed. |
| Error handling and logging | JSON logs with a request ID and no readings. See defect 3. |
| Network binding | `serve` binds 127.0.0.1. The container listens on 0.0.0.0 inside the container and compose publishes 127.0.0.1 only; the compose file has never been run. |
| Delayed-label monitoring | Labels join to predictions by ID; performance alerts wait for enough labels. No change needed. |
| Drift simulation | Seeded and reproducible. An earlier flaw (correlated temperatures drawn independently) was fixed before the results were recorded. |
| Recorded results against the dashboard and docs | Tests compare the dashboard's embedded data and the numbers in README and docs with `docs/results/*.json`. |

## Defects fixed

1. **Hash, then re-read.** `Registry.load` verified a model file's SHA-256 and then
   read the file again to deserialise it. A file swapped between the two steps would
   have been loaded unverified. It now reads the bytes once, hashes those bytes and
   deserialises the same bytes.
2. **Interrupted promotion.** If the process stopped after the registry switched
   models but before the retraining request was marked promoted, promoting again
   failed because the incumbent had changed. Promotion now recognises that the
   candidate is already active and completes the record.
3. **Unclear failures on malformed input.** A labelled batch without a
   `machine_failure` column, a labels file without `prediction_id` or `label`, and a
   `--labels` column missing from a batch each ended in an obscure error. They now
   fail with a one-line message.
4. **Dashboard compatible with a strict policy.** A legend swatch set a `style`
   attribute, which a Content-Security-Policy of `style-src 'self'` would block. It
   is now set through the CSS object model.

Each fix has a test that failed before the change.

## Known limitations, not fixed

- A failed database insert during registration can leave an orphan model folder.
- Evaluation uses the model that is active when it runs, not when the request was filed.
- `registry promote` can promote any model whose status is `candidate`. Models that
  were rejected cannot be promoted.
- The prediction log has no retention limit.
- Range warnings look at one input at a time.
- `docs/results/load-test.json` and the first retraining demonstration were recorded
  on an earlier registration of the same model as the other results.
- The cause of one latency stall (up to 48 s on a few requests) was never found and
  has not recurred.
- No authentication. Keep the server on localhost.

## Hosting of the dashboard

The static `site/` directory is served from Cloudflare Workers Static Assets at
<https://ml-production-lab.dcsgandrade.workers.dev>. It was deployed by hand, so no
deployment configuration is kept in this repository. Only static files are served;
the FastAPI service is not exposed anywhere.

Checked on 2026-12-12 against the live site:

- `app.js`, `model.js`, `style.css` and `data/dashboard.js` are byte-identical (SHA-256)
  to the committed files, and `/` matches `site/index.html`. `/index.html`
  redirects to `/`. `_headers` is applied but not itself served (404).
- Every response, including a 404, carries the headers in `site/_headers`: the strict
  CSP, `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a
  restrictive `Permissions-Policy`, COOP, CORP and HSTS (one year, without
  `includeSubDomains`).
- In a browser: no console messages, four same-origin requests, no cookies or local
  storage, `eval` blocked, no horizontal overflow at 375 px in dark mode, the
  simulator responds to its controls and the browser-versus-Python table reports
  agreement (largest difference 5.4e-20).
- Cloudflare adds its own `Report-To` and `NEL` headers (network-error reporting to
  Cloudflare, with a sample rate of 0). They are not part of this project.
- Plain `http://` is served without a redirect on `workers.dev`. HSTS applies after
  the first HTTPS visit.
- Not checked: other browsers, other networks, and the Cloudflare account settings.

## Docker and CI

The recorded GitHub Actions run for the milestone pull request passed both jobs:
tests and linters on Linux with Python 3.11, then an image build, a readiness check
and one prediction through the container. The compose file is not used by CI and has
never been run. Docker is not installed on the development machine and was not
installed for this audit.

## Wording

Figures used in the README and dashboard are checked against `docs/results/` by
`tests/test_recorded_results.py`. The project does not claim real-world
predictive-maintenance effectiveness, a verified failure horizon, performance on
industrial equipment, a service-level guarantee, drift observed in real operation,
or a continuously hosted inference service.

## Licensing and privacy

- **Code:** MIT, copyright Diogo Andrade ([LICENSE](../LICENSE)).
- **Data:** UCI AI4I 2020, CC BY 4.0, not redistributed; derived results keep the
  attribution ([data provenance](data_provenance.md)).
- **Dependencies:** 38 pinned packages, all permissive, one weak-copyleft
  (`certifi`, MPL-2.0, development only and not bundled). Read from package metadata
  in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md); not a legal opinion.
- **Public snapshot:** built from an explicit allowlist of files in Git's `HEAD`, as a
  new repository with one commit, so the research history is not published. The
  snapshot was scanned for personal email addresses, Windows account names and
  drive paths, `/home/` paths, credentials and token prefixes, private keys,
  databases, logs, serialised models and binaries over 300 KB. The scan itself is
  `tests/test_privacy.py`, which runs in the test suite.
