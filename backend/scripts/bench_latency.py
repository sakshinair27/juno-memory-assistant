"""Latency benchmark for one chat turn, stage by stage.

    python -m scripts.bench_latency               # 8 scripted turns, non-streaming
    python -m scripts.bench_latency --stream      # same turns, streaming (adds time to first token)

Runs in its own Postgres schema ("bench") with a few seeded facts, so real
memory is untouched. Memory writes are queued in the background exactly like
the API does, so they don't count toward reply latency.
Cost: about 2-3 cents per run.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["TASKS_SCHEMA"] = "bench"
os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")

from app.agent import graph as G  # noqa: E402
from app.db import make_pool  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.mcp_client import TaskTools  # noqa: E402
from app.memory.store import MemoryStore  # noqa: E402

SEED = [("User prefers concise answers", "preference", True), ("User lives in Denver", "location", False),
        ("User is vegetarian", "health", False), ("User is training for a half marathon in May", "goal", False),
        ("User works as a data analyst at a fintech startup", "work", False)]

TURNS = [
    "Any dinner ideas for tonight?",
    "What should I do this weekend?",
    "How many weeks until my race if it's mid-May?",
    "What's the capital of Australia?",
    "Can you suggest a good book for my commute?",
    "I just switched teams, I'm on the fraud models team now.",
    "Give me a quick stretching routine.",
    "Explain what a p-value is in one paragraph.",
]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    store = MemoryStore(make_pool(schema="bench"))
    embedder = get_embedder()
    store.clear()
    for text, cat, pinned in SEED:
        store.add(text, cat, embedder.embed_passage(text), pinned=pinned)
    stage: dict[str, float] = {}
    orig_route = G.MemoryAgent.route

    def timed_route(self, s):
        t = time.perf_counter()
        try:
            return orig_route(self, s)
        finally:
            stage["route"] = time.perf_counter() - t
    G.MemoryAgent.route = timed_route

    agent = G.MemoryAgent(store, embedder, TaskTools())
    agent.tools.definitions()  # discovery outside the timed region

    rows = []
    for _ in range(args.repeat):
        for msg in TURNS:
            first: list[float] = []
            t0 = time.perf_counter()
            on_text = (lambda _d: first.append(time.perf_counter() - t0) if not first else None) if args.stream else None
            kw = {"on_text": on_text} if args.stream else {}
            out = agent.run("bench", msg, [], background_memory=True, **kw)
            total = time.perf_counter() - t0
            rows.append({"route": stage.get("route", 0.0), "first": first[0] if first else None, "total": total})
            r = out.get("route") or {}
            print(f"[{'M' if r.get('needs_memory') else '-'}{'F' if r.get('may_contain_facts') else '-'}] "
                  f"route {stage.get('route', 0):5.2f}s  first token {first[0] if first else float('nan'):5.2f}s  "
                  f"full reply {total:5.2f}s  | {msg[:48]}", flush=True)
    agent.shutdown()

    def summary(key: str) -> str:
        xs = [r[key] for r in rows if r[key] is not None]
        return f"p50 {statistics.median(xs):.2f}s  p95 {pct(xs, 0.95):.2f}s" if xs else "n/a"
    print(f"\nroute:       {summary('route')}")
    if args.stream:
        print(f"first token: {summary('first')}")
    print(f"full reply:  {summary('total')}")
    store.clear()


if __name__ == "__main__":
    main()
