"""Concurrent load test against a running instance.

Sends eval questions to /search (or /ask) with a fixed number of concurrent
clients and reports throughput and latency percentiles.

    python scripts/loadtest.py --url http://localhost:8080 --concurrency 50 --requests 1000
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx


def pct(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))]


async def run(url, endpoint, questions, concurrency, total):
    latencies, errors = [], 0
    counter = iter(range(total))

    async def worker(client):
        nonlocal errors
        for i in counter:
            q = questions[i % len(questions)]
            body = {"query": q} if endpoint == "search" else {"question": q}
            start = time.perf_counter()
            try:
                resp = await client.post(f"{url}/{endpoint}", json=body)
                if resp.status_code != 200:
                    errors += 1
            except httpx.HTTPError:
                errors += 1
            latencies.append(1000 * (time.perf_counter() - start))

    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(timeout=60, limits=limits) as client:
        start = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        elapsed = time.perf_counter() - start

    return {"endpoint": f"/{endpoint}", "concurrency": concurrency, "requests": total, "errors": errors,
            "throughput_rps": round(total / elapsed, 1), "mean_ms": round(statistics.mean(latencies), 1),
            "p50_ms": round(pct(latencies, 50), 1), "p95_ms": round(pct(latencies, 95), 1),
            "p99_ms": round(pct(latencies, 99), 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--endpoint", choices=["search", "ask"], default="search")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--questions", default="eval/questions.jsonl")
    args = parser.parse_args()

    questions = [json.loads(line)["question"] for line in open(args.questions)]
    result = asyncio.run(run(args.url, args.endpoint, questions, args.concurrency, args.requests))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
