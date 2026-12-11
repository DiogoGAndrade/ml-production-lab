# Third-party notices

The project code is released under the [MIT licence](LICENSE). That licence covers the
original code in this repository only. Nothing below is copied into the repository or
redistributed by it: dependencies are installed from PyPI at the pinned versions in
`requirements.lock` and `requirements-dev.lock`.

## Dataset

AI4I 2020 Predictive Maintenance Dataset, Stephan Matzka, UCI Machine Learning
Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode),
DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C). The data is not stored in this
repository; `mlpl ingest` downloads it from UCI and checks its SHA-256. The recorded
results, the dashboard's reference histograms and the model exported to the dashboard
are derived from it and carry the same attribution. They are not covered by the MIT
licence; the CC BY 4.0 conditions apply to them. See
[docs/data_provenance.md](docs/data_provenance.md).

## Python dependencies

Licences are read from each installed package's own metadata on 2026-12-11.

| Package | Version | Licence | Used |
|---|---|---|---|
| annotated-doc | 0.0.7 | MIT | runtime |
| annotated-types | 0.8.0 | MIT | runtime |
| anyio | 4.16.0 | MIT | runtime |
| certifi | 2026.11.20 | Mozilla Public License 2.0 (MPL 2.0) | development only |
| click | 8.5.1 | BSD-3-Clause | runtime |
| cloudpickle | 3.1.3 | BSD-3-Clause | runtime |
| colorama | 0.4.6 | BSD License | development only |
| fastapi | 0.167.0 | MIT | runtime |
| h11 | 0.16.0 | MIT License | runtime |
| httpcore | 1.0.9 | BSD-3-Clause | development only |
| httpx | 0.29.0 | BSD-3-Clause | development only |
| idna | 3.22 | BSD-3-Clause | runtime |
| iniconfig | 2.3.1 | MIT | development only |
| joblib | 1.6.0 | BSD-3-Clause | runtime |
| mypy_extensions | 1.2.0 | MIT | runtime |
| narwhals | 2.31.0 | MIT | runtime |
| numpy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | runtime |
| opentelemetry-api | 1.46.1 | Apache-2.0 | runtime |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | runtime |
| pandas | 3.1.2 | BSD-3-Clause | runtime |
| pandera | 0.36.0 | MIT License | runtime |
| pluggy | 1.7.0 | MIT License | development only |
| pydantic | 2.14.4 | MIT | runtime |
| pydantic_core | 2.50.5 | MIT | runtime |
| Pygments | 2.21.0 | BSD-2-Clause | development only |
| pytest | 9.2.0 | MIT | development only |
| python-dateutil | 4.0.0 | BSD-3-Clause | runtime |
| ruff | 0.17.7 | MIT | development only |
| scikit-learn | 1.9.1 | BSD-3-Clause | runtime |
| scipy | 1.17.1 | BSD License | runtime |
| starlette | 1.10.0 | BSD-3-Clause | runtime |
| threadpoolctl | 3.8.0 | BSD-3-Clause | runtime |
| typeguard | 4.7.0 | MIT | runtime |
| typing-inspect | 0.9.0 | MIT License | runtime |
| typing-inspection | 0.4.5 | MIT | runtime |
| typing_extensions | 4.16.0 | PSF-2.0 | runtime |
| tzdata | 2026.6 | Apache-2.0 | runtime |
| uvicorn | 0.56.0 | BSD-3-Clause | runtime |

All are permissive and compatible with MIT. The only weak copyleft licence is
MPL-2.0 (`certifi`, development only, not bundled). The licence column is whatever the
package declares; this table is not a legal opinion.

## Other

- GitHub Actions `actions/checkout` and `actions/setup-python` (both MIT) are run in CI
  and not copied.
- The container image starts from the official `python:3.11-slim` image (Debian and
  Python, under their own licences); images are not distributed.
- The dashboard loads no external scripts, fonts, styles or trackers.
