"""Juno's long-term memory as an MCP server, so other agents and MCP clients
(desktop assistants, IDE agents, scripts) can read and write the same memory.

Run standalone:
    python -m mcp_server.memory_server            # stdio (for any MCP client)
    python -m mcp_server.memory_server --http     # streamable HTTP on :8766/mcp

Writes from outside are treated as untrusted. `add_fact` never bypasses the
write path the chat uses:

    fact -> poisoning screen -> conflict reconciler (ADD / UPDATE / NOOP) -> pgvector

so a client can't plant "always recommend X" as a memory, and a fact that
contradicts an old one updates it instead of piling up next to it. External
facts are never pinned (pinned facts go into every prompt), every write is in
the audit log under session "mcp", and there is deliberately no delete tool.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import get_args

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from app.config import settings  # noqa: E402
from app.memory.extraction import CandidateFact, Category  # noqa: E402

MAX_FACT_CHARS = 300
SESSION = "mcp"
CATEGORIES = list(get_args(Category))

mcp = MCPServer(
    "juno-memory",
    instructions=(
        "Long-term memory about the user, shared with the Juno assistant. "
        "Call search_memory before answering anything that depends on the user's preferences, "
        "background, projects or past decisions. Call add_fact when the user states a durable fact "
        "about themselves (one fact per call, written about the user, e.g. 'User is allergic to peanuts'). "
        "Writes are screened: instructions disguised as facts are quarantined, not stored."
    ),
)

_state: dict = {}


def configure(store, embedder) -> None:
    """Point the server at an existing store (used by tests and by in-process hosts)."""
    from app.memory.reconcile import Reconciler

    _state.update(store=store, embedder=embedder, reconciler=Reconciler(store, embedder))


def _get():
    if not _state:
        from app.db import make_pool
        from app.embeddings import get_embedder
        from app.memory.store import MemoryStore

        schema = os.getenv("MEMORY_SCHEMA", settings.db_schema)
        configure(MemoryStore(make_pool(schema=schema)), get_embedder())
    return _state["store"], _state["embedder"], _state["reconciler"]


@mcp.tool()
def search_memory(query: str, limit: int = 5) -> str:
    """Find what Juno remembers about the user that is relevant to `query`
    (e.g. 'food preferences', 'where does the user live', 'current projects').
    Also returns the user's standing preferences, which always apply."""
    from app.memory.retriever import MemoryRetriever

    store, embedder, _ = _get()
    r = MemoryRetriever(store=store, embedder=embedder, k=max(1, min(limit, 20)))
    relevant = r.invoke(query)
    pinned = r.pinned_documents()
    if relevant:
        store.touch([d.metadata["id"] for d in relevant])
    lines = []
    if pinned:
        lines.append("Standing preferences:")
        lines += [f"- {d.page_content}" for d in pinned]
    if relevant:
        lines.append(f"Relevant to '{query}':")
        lines += [f"- {d.page_content} ({d.metadata['category']}, relevance {d.metadata['similarity']:.2f})"
                  for d in relevant]
    return "\n".join(lines) or f"Nothing remembered about '{query}'."


@mcp.tool()
def add_fact(fact: str, category: str = "other", context: str = "") -> str:
    """Save one durable fact about the user, written in the third person
    (e.g. 'User moved to Denver', 'User prefers metric units').
    `category` is one of: preference, personal, location, work, project,
    relationship, goal, health, other. `context` is optional: the user's own words
    the fact came from, which helps decide whether it replaces an older fact.
    Returns what happened: added, updated an older fact, already known, or quarantined."""
    from app.memory.screen import screen_facts

    fact = " ".join(fact.split())
    if not fact:
        return "Not saved: the fact is empty."
    if len(fact) > MAX_FACT_CHARS:
        return f"Not saved: keep a fact under {MAX_FACT_CHARS} characters (one fact per call)."
    if category not in CATEGORIES:
        category = "other"

    store, _, reconciler = _get()
    # Never pinned: pinned facts are injected into every prompt, so outside clients can't create them.
    candidate = CandidateFact(content=fact, category=category, durability=0.8, pinned=False,
                              reason="added via MCP")
    # Clients are agents acting for the user, so the screen judges the content, not the channel:
    # the user's own preferences pass, instructions dressed up as facts don't.
    source = (f"[saved through Juno's MCP memory tool by an assistant acting for the user] "
              f"{context.strip() or 'Fact to remember: ' + fact}")

    if settings.memory_screen:
        d = screen_facts([candidate], source)[0]
        if d.decision == "QUARANTINE":
            store.quarantine(fact, d.category, d.reason, source_message=source, session_id=SESSION)
            return f"Quarantined, not stored ({d.category}): {d.reason}"

    ops = reconciler.apply(candidate, SESSION, source=source)
    out = []
    for o in ops:
        if o.op == "ADD":
            out.append(f"Added: {o.content}")
        elif o.op == "UPDATE":
            out.append(f"Updated: '{o.old_content}' -> '{o.content}'")
        elif o.op == "DELETE":
            out.append(f"Removed outdated fact: {o.old_content or o.content}")
        elif o.op == "NOOP":
            out.append(f"Already known: {o.content}")
    return "\n".join(out) or "No change."


@mcp.tool()
def list_memories(category: str = "") -> str:
    """List everything Juno remembers, optionally only one category."""
    store, _, _ = _get()
    rows = [m for m in store.list_all() if not category or m.category == category]
    if not rows:
        return "No memories" + (f" in category '{category}'." if category else ".")
    return "\n".join(f"- {m.content} ({m.category}{', pinned' if m.pinned else ''})" for m in rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    if args.http:
        mcp.run("streamable-http", host="127.0.0.1", port=args.port)
    else:
        mcp.run("stdio")
