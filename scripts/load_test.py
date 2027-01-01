"""Measure latency of a running API.

Run while the service is up:  python scripts/load_test.py
"""

import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

URL = "http://127.0.0.1:8000/predict"
TRIP = {"pickup_datetime": "2024-02-05T08:30:00", "pickup_zone": 161, "dropoff_zone": 236}
REQUESTS = 1000
CONCURRENCY = 10


def main():
    with httpx.Client(timeout=30) as client:

        def one_request(_):
            start = time.perf_counter()
            ok = client.post(URL, json=TRIP).status_code == 200
            return (time.perf_counter() - start) * 1000, ok

        started = time.perf_counter()
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            results = list(pool.map(one_request, range(REQUESTS)))
        elapsed = time.perf_counter() - started

    latencies = [ms for ms, _ in results]
    failures = sum(not ok for _, ok in results)
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    print(f"requests: {REQUESTS}, concurrency: {CONCURRENCY}, failures: {failures}")
    print(f"p50: {p50:.1f} ms | p95: {p95:.1f} ms | p99: {p99:.1f} ms")
    print(f"throughput: {REQUESTS / elapsed:.0f} requests/s")


if __name__ == "__main__":
    main()
