"""Send real requests to a running API and show what comes back.

python scripts/smoke_requests.py [--url http://127.0.0.1:8000]
"""

import argparse
import json
import sys

import httpx

NORMAL = {
    "type": "L",
    "air_temperature_k": 300.1,
    "process_temperature_k": 310.2,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.2,
    "tool_wear_min": 50,
}
STRAINED = {**NORMAL, "rotational_speed_rpm": 1300, "torque_nm": 65.0, "tool_wear_min": 215}

CALLS = [
    ("health", "GET", "/v1/health", None, 200),
    ("readiness", "GET", "/v1/ready", None, 200),
    ("model metadata", "GET", "/v1/model", None, 200),
    ("single, ordinary conditions", "POST", "/v1/predictions", NORMAL, 200),
    ("single, strained tool", "POST", "/v1/predictions", STRAINED, 200),
    ("single, outside training range", "POST", "/v1/predictions", {**NORMAL, "torque_nm": 95}, 200),
    ("batch", "POST", "/v1/predictions/batch", {"records": [NORMAL, STRAINED]}, 200),
    ("rejected: unknown type", "POST", "/v1/predictions", {**NORMAL, "type": "X"}, 422),
    ("rejected: leakage column", "POST", "/v1/predictions", {**NORMAL, "hdf": 1}, 422),
    ("monitoring summary", "GET", "/v1/monitoring/summary", None, 200),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    failures = 0
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for title, method, path, body, expected in CALLS:
            response = client.request(method, path, json=body)
            ok = response.status_code == expected
            failures += not ok
            text = json.dumps(response.json())
            print(f"[{'ok' if ok else 'FAIL'}] {title}: {method} {path} -> {response.status_code}")
            print(f"      {text[:420]}{'…' if len(text) > 420 else ''}")
    print(f"{len(CALLS) - failures}/{len(CALLS)} responses had the expected status")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
