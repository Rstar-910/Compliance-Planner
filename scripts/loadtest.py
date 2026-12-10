"""Fire N parallel /v1/plan requests and check the service holds up.

    python -m scripts.loadtest --url http://localhost:8000 --concurrency 30 --requests 60 \
        [--fake-stats http://localhost:9000/stats]

Reports status codes, p50/p95 latency, and checks that the server's /v1/usage spend and token
totals grew by exactly the sum of every response's X-Cost-USD / X-Input-Tokens / X-Output-Tokens
headers - failed requests included, since they may have spent money before failing.
With --fake-stats it also prints, per fake model, the most requests seen in any 60 s window,
to compare with the configured requests_per_minute.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import random
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--concurrency", type=int, default=30)
    ap.add_argument("--requests", type=int, default=60)
    ap.add_argument("--max-cost", type=float, default=None)
    ap.add_argument("--fake-stats", default=None)
    args = ap.parse_args()

    scenarios = [json.loads(line)["scenario"] for line in open(ROOT / "eval/scenarios.jsonl")]
    async with httpx.AsyncClient(base_url=args.url, timeout=300, limits=httpx.Limits(max_connections=200)) as c:
        before = (await c.get("/v1/usage")).json()
        sem = asyncio.Semaphore(args.concurrency)
        results = []

        async def one(i):
            body = {"scenario": random.Random(i).choice(scenarios)}
            if args.max_cost:
                body["max_cost_usd"] = args.max_cost
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await c.post("/v1/plan", json=body)
                    h = r.headers
                    results.append((r.status_code, time.perf_counter() - t0, r.json(),
                                    (float(h.get("x-cost-usd", 0)), int(h.get("x-input-tokens", 0)),
                                     int(h.get("x-output-tokens", 0)))))
                except httpx.HTTPError as e:
                    results.append(("client_error:" + type(e).__name__, time.perf_counter() - t0, {}, (0.0, 0, 0)))

        t0 = time.perf_counter()
        await asyncio.gather(*[one(i) for i in range(args.requests)])
        wall = time.perf_counter() - t0
        after = (await c.get("/v1/usage")).json()

    codes = collections.Counter(str(s) for s, *_ in results)
    lat = sorted(t for s, t, *_ in results if s == 200)
    def pct(q):
        return lat[min(len(lat) - 1, int(q * (len(lat) - 1)))] if lat else 0
    hdr_cost = sum(u[0] for *_, u in results)
    hdr_in, hdr_out = sum(u[1] for *_, u in results), sum(u[2] for *_, u in results)
    errors = collections.Counter(b.get("error", {}).get("type") for s, _, b, _ in results if s != 200)
    spent = after["spent_usd"] - before["spent_usd"]
    d_in, d_out = after["input_tokens"] - before["input_tokens"], after["output_tokens"] - before["output_tokens"]
    print(json.dumps({
        "requests": args.requests, "concurrency": args.concurrency, "wall_s": round(wall, 1),
        "status_codes": dict(codes), "error_types": {str(k): v for k, v in errors.items()},
        "latency_s": {"p50": round(pct(0.5), 2), "p95": round(pct(0.95), 2)},
        "sum_of_cost_headers_usd": round(hdr_cost, 6), "server_spend_delta_usd": round(spent, 6),
        "sum_of_token_headers": {"in": hdr_in, "out": hdr_out}, "server_tokens_delta": {"in": d_in, "out": d_out},
        # headers carry 6 decimals; /v1/usage is rounded to 6 too
        "totals_match": abs(hdr_cost - spent) <= 1e-6 * (len(results) + 2) and (hdr_in, hdr_out) == (d_in, d_out),
    }, indent=2))
    if args.fake_stats:
        async with httpx.AsyncClient() as c:
            print("fake provider stats:", json.dumps((await c.get(args.fake_stats)).json(), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
