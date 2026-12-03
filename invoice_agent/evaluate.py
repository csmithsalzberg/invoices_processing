"""Eval harness: run the bundled suites end-to-end with any LLM provider and
grade against `expectations.EXPECTED`.

    python main.py --eval --llm claude     # once ANTHROPIC_API_KEY is set
    python main.py --eval --llm offline    # baseline

Each suite runs in an isolated temporary ledger, so evals never touch the
real AP ledger and are order-deterministic.
"""

from __future__ import annotations

import dataclasses
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

from . import db
from .config import Settings
from .expectations import EVAL_AS_OF, EXPECTED, SUITES, grade
from .graph import build_graph, process_invoice
from .llm import LLMClient


def run_suite(suite: str, base: Settings, llm: Optional[LLMClient], workdir: Path, on_result: Optional[Callable[[dict], None]] = None) -> dict:
    settings = dataclasses.replace(
        base,
        db_path=workdir / f"{suite}.db",
        runs_dir=workdir / "runs",
        log_path=workdir / "eval.jsonl",
        as_of=EVAL_AS_OF,
    )
    db.init_db(settings.db_path, reset=True)
    graph = build_graph(settings, llm)
    results: dict[str, dict] = {}
    started = time.monotonic()
    for name in sorted(EXPECTED[suite]):
        r = process_invoice(SUITES[suite] / name, settings, llm, graph=graph)
        results[name] = r
        if on_result:
            on_result(r)
    rows = grade(suite, results)
    return {
        "suite": suite,
        "rows": rows,
        "passed": sum(r["ok"] for r in rows),
        "status_accuracy": sum(r["status_ok"] for r in rows) / len(rows),
        "total": len(rows),
        "seconds": round(time.monotonic() - started, 1),
        "llm_calls": sum(r["llm"]["calls"] for r in results.values()),
        "input_tokens": sum(r["llm"]["input_tokens"] for r in results.values()),
        "output_tokens": sum(r["llm"]["output_tokens"] for r in results.values()),
        # Only meaningful with an LLM configured: steps that had to fall back to deterministic logic.
        "fallbacks": 0 if llm is None else sum(1 for r in results.values() for e in r["events"] if e["event"] == "llm_fallback" or e["data"].get("method") in ("heuristic", "template")),
    }


def run_eval(base: Settings, llm: Optional[LLMClient], suites: Optional[list[str]] = None, on_result=None) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="invoice-eval-") as tmp:
        return [run_suite(s, base, llm, Path(tmp), on_result) for s in suites or list(EXPECTED)]
