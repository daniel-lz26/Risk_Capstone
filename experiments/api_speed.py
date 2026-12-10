"""
Testing how fast each endpoint is.

Calls every endpoint 50 times in-process (no network delay) and prints the median and slowest response in ms.
Each endpoint is called once first and not timed, so the one-time model/SHAP loading for /simulate is left out.

Usage (from repo root):
    python experiments/api_speed.py
"""

import statistics
import sys
import time

from fastapi.testclient import TestClient

sys.path.insert(0, ".")
from api.main import app

CALLS = 50
TARGET_MS = 500
ISO3 = "BOL"

client = TestClient(app)
ENDPOINTS = {
    "/health": lambda: client.get("/health"),
    "/countries": lambda: client.get("/countries"),
    "/heatmap": lambda: client.get("/heatmap"),
    "/metrics": lambda: client.get("/metrics"),
    "/countries/{iso3}/history": lambda: client.get(f"/countries/{ISO3}/history"),
    "/countries/{iso3}/forecast": lambda: client.get(f"/countries/{ISO3}/forecast"),
    "/countries/{iso3}/attribution": lambda: client.get(f"/countries/{ISO3}/attribution"),
    "/simulate": lambda: client.post("/simulate", json={"iso3": ISO3, "overrides": {"inflation": 5.0}}),
}

print(f"{'Endpoint':32}{'Median (ms)':>12}{'Slowest (ms)':>14}")
for name, call in ENDPOINTS.items():
    assert call().status_code == 200, name
    times = []
    for _ in range(CALLS):
        start = time.perf_counter()
        response = call()
        times.append((time.perf_counter() - start) * 1000)
        assert response.status_code == 200, name
    print(f"{name:32}{statistics.median(times):>12.1f}{max(times):>14.1f}")
    assert max(times) < TARGET_MS, f"{name} took {max(times):.0f} ms"
print(f"All {len(ENDPOINTS)} endpoints finished every call under {TARGET_MS} ms.")
