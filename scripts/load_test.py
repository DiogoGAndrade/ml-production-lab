"""A modest, reproducible load test against a running local API.

    python -m ml_production_lab serve            # in one terminal
    python scripts/load_test.py                  # in another

Latency is measured at the client, so it includes HTTP and client overhead.
Client and server share one machine, so this is not a capacity figure.
"""

import argparse
import json
import os
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from ml_production_lab import pipeline, simulation
from ml_production_lab.config import Paths

SEED = 20261210
SCENARIOS = [
    # name, concurrency, requests, rows per request
    ("single, 1 client", 1, 500, 1),
    ("single, 4 clients", 4, 1000, 1),
    ("single, 16 clients", 16, 1000, 1),
    ("batch of 100, 1 client", 1, 100, 100),
]


def payloads(paths: Paths, rows: int) -> list[dict]:
    registry = pipeline.registry_for(paths)
    artifact = registry.load(registry.active().model_id)
    batch = simulation.Simulator(artifact["reference"]["features"], seed=SEED).sample(rows)
    return batch.to_dict(orient="records")


def run(url: str, concurrency: int, requests: int, size: int, records: list[dict]) -> dict:
    bodies = [records[(i * size) % (len(records) - size) :][:size] for i in range(requests)]
    path = "/v1/predictions" if size == 1 else "/v1/predictions/batch"

    with httpx.Client(base_url=url, timeout=120) as client:

        def call(body: list[dict]) -> tuple[float, bool]:
            started = time.perf_counter()
            response = client.post(path, json=body[0] if size == 1 else {"records": body})
            return 1000 * (time.perf_counter() - started), response.status_code == 200

        for body in bodies[:20]:  # warm-up, not measured
            call(body)
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(call, bodies))
        elapsed = time.perf_counter() - started

    latencies = [latency for latency, _ in results]
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    return {
        "concurrency": concurrency,
        "requests": requests,
        "rows_per_request": size,
        "errors": sum(not ok for _, ok in results),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 2),
            "p50": round(float(p50), 2),
            "p95": round(float(p95), 2),
            "p99": round(float(p99), 2),
            "max": round(max(latencies), 2),
        },
        "over_1s": sum(latency > 1000 for latency in latencies),
        "requests_per_second": round(requests / elapsed, 1),
        "rows_per_second": round(requests * size / elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    paths = Paths.from_environment()
    ready = httpx.get(f"{args.url}/v1/ready", timeout=10)
    ready.raise_for_status()
    records = payloads(paths, 5000)
    report = {
        "model_id": ready.json()["model_version"],
        "machine": {
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "seed": SEED,
        "scenarios": {
            name: run(args.url, concurrency, requests, size, records)
            for name, concurrency, requests, size in SCENARIOS
        },
    }
    pipeline.write_json(paths.reports / "load-test.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
