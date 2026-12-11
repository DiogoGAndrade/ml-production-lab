import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_production_lab import data, simulation, site_export, training

REPOSITORY = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


@pytest.fixture(scope="module")
def trained():
    from conftest import make_raw_frame

    frame = data.canonicalise(make_raw_frame(n=3000, seed=12))
    pipeline = training.fit(
        "hist_gradient_boosting", {"max_iter": 40, "early_stopping": False}, 1, frame
    )
    artifact = training.make_artifact(
        pipeline, "hist_gradient_boosting", 0.3, frame, training.predict(pipeline, frame)
    )
    rows = simulation.Simulator(artifact["reference"]["features"], seed=1).sample(300)
    return artifact, rows


def test_unsupported_model_families_export_no_browser_model(trained):
    artifact, _ = trained

    assert site_export.browser_model({**artifact, "family": "random_forest"}) is None


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_browser_inference_matches_python(trained, tmp_path):
    artifact, rows = trained
    payload = {
        "model": site_export.browser_model(artifact),
        "rows": rows.to_dict(orient="records"),
    }
    (tmp_path / "case.json").write_text(json.dumps(payload), encoding="utf-8")
    script = (
        "const m=require(process.argv[1]);"
        "const c=JSON.parse(require('fs').readFileSync(process.argv[2],'utf8'));"
        "console.log(JSON.stringify(c.rows.map(r=>m.predict(c.model,r))));"
    )

    output = subprocess.run(
        [NODE, "-e", script, str(REPOSITORY / "site" / "model.js"), str(tmp_path / "case.json")],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout

    expected = training.predict(artifact["pipeline"], rows)
    np.testing.assert_allclose(json.loads(output), expected, atol=1e-9)


def test_committed_dashboard_data_is_public_safe():
    path = REPOSITORY / "site" / "data" / "dashboard.js"
    if not path.exists():
        pytest.skip("dashboard data has not been exported")
    text = path.read_text(encoding="utf-8")

    for private in (":\\\\", "C:/", "Users", "/home/", "@gmail"):
        assert private not in text
    assert '"simulated": true' in text or '"simulated":true' in text


SITE = REPOSITORY / "site"
RESULTS = REPOSITORY / "docs" / "results"


def _dashboard() -> dict:
    path = SITE / "data" / "dashboard.js"
    if not path.exists():
        pytest.skip("dashboard data has not been exported")
    text = path.read_text(encoding="utf-8")
    prefix, suffix = "window.DASHBOARD = ", ";\n"
    assert text.startswith(prefix)
    assert text.endswith(suffix)
    return json.loads(text[len(prefix) : -len(suffix)])


def test_fixed_parity_inputs_cover_every_type_and_leave_the_training_range(trained):
    artifact, _ = trained

    cases = site_export.parity_cases(artifact)

    assert {row["type"] for row in cases["inputs"]} == {"L", "M", "H"}
    assert max(row["torque_nm"] for row in cases["inputs"]) > 90
    frame = pd.DataFrame(cases["inputs"])
    assert cases["python_probabilities"] == training.predict(artifact["pipeline"], frame).tolist()


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_committed_browser_model_reproduces_the_saved_python_scores(tmp_path):
    """Fixed inputs, scored by the real served model in Python when the page was exported."""
    dashboard = _dashboard()
    payload = {"model": dashboard["browser_model"], "inputs": dashboard["parity"]["inputs"]}
    (tmp_path / "case.json").write_text(json.dumps(payload), encoding="utf-8")
    script = (
        "const m=require(process.argv[1]);"
        "const c=JSON.parse(require('fs').readFileSync(process.argv[2],'utf8'));"
        "console.log(JSON.stringify(c.inputs.map(r=>m.predict(c.model,r))));"
    )

    output = subprocess.run(
        [NODE, "-e", script, str(SITE / "model.js"), str(tmp_path / "case.json")],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout

    assert len(dashboard["parity"]["inputs"]) >= 15
    np.testing.assert_allclose(
        json.loads(output), dashboard["parity"]["python_probabilities"], rtol=0, atol=1e-9
    )


def test_dashboard_embeds_exactly_the_recorded_results():
    dashboard = _dashboard()

    for key, name in (
        ("training", "training"),
        ("scenarios", "scenarios"),
        ("retraining", "retraining"),
        ("load_test", "load-test"),
    ):
        recorded = json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        assert dashboard[key] == recorded, key
    first = json.loads((RESULTS / "retraining_initial_criteria.json").read_text(encoding="utf-8"))
    assert {n: c["decision"]["approved"] for n, c in first["cases"].items()} == {
        n: c["approved"] for n, c in dashboard["retraining_initial_criteria"].items()
    }
    assert dashboard["training"]["model_id"] == dashboard["scenarios"]["model_id"]


def _headers() -> dict[str, str]:
    lines = (SITE / "_headers").read_text(encoding="utf-8").splitlines()
    rules = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    assert rules[0] == "/*"
    return {
        name.strip().lower(): value.strip()
        for name, value in (line.split(":", 1) for line in rules[1:])
    }


def test_static_security_headers_are_strict():
    headers = _headers()
    policy = dict(
        part.strip().split(" ", 1) for part in headers["content-security-policy"].split(";")
    )

    assert policy["default-src"] == "'none'"
    assert policy["script-src"] == "'self'"
    assert policy["style-src"] == "'self'"
    assert policy["connect-src"] == "'none'"
    assert policy["frame-ancestors"] == "'none'"
    assert policy["object-src"] == "'none'"
    assert policy["base-uri"] == "'none'"
    assert policy["form-action"] == "'none'"
    assert not {"'unsafe-inline'", "'unsafe-eval'"} & set(
        headers["content-security-policy"].split()
    )
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["strict-transport-security"].startswith("max-age=")
    assert "camera=()" in headers["permissions-policy"]
    assert headers["cross-origin-opener-policy"] == "same-origin"


def test_the_page_works_under_that_policy():
    """No inline script or style, no network calls, no code from strings, no external hosts."""
    page = (SITE / "index.html").read_text(encoding="utf-8")
    code = (SITE / "app.js").read_text(encoding="utf-8") + (SITE / "model.js").read_text(
        encoding="utf-8"
    )

    assert "<style" not in page
    assert not re.search(r"\sstyle\s*=", page)
    assert not re.search(r"\son[a-z]+\s*=", page)
    assert not re.search(r"<script(?![^>]*\ssrc=)", page)
    for forbidden in (
        r"\bfetch\(",
        "XMLHttpRequest",
        "WebSocket",
        "sendBeacon",
        r"\beval\(",
        "new Function",
        "innerHTML",
        "document.write",
        r"setAttribute\(\s*[\"']style",
        r"\bstyle\s*:",
    ):
        assert not re.search(forbidden, code), forbidden
    hosts = set(re.findall(r'(?:src|href)="https?://([^/"]+)', page + code))
    assert hosts <= {"doi.org", "creativecommons.org", "github.com"}


def test_the_page_says_what_is_recorded_and_what_runs_locally():
    page = (SITE / "index.html").read_text(encoding="utf-8")

    assert "A recorded replay, not a live service" in page
    assert "Computed in your browser" in page
    assert "Recorded from local runs" in page
    assert "Runs only on a local machine" in page
    assert page.count('class="provenance"') == 7
