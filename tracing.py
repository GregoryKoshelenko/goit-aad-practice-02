"""Трасування. Локально trace записується у trace.json, без хмари й ключа.

LocalTracer успадковує базовий tracer LangChain, тому запис має ту саму структуру Run, що й у LangSmith.
Для хмари код не змінюється: достатньо LANGSMITH_TRACING=true та LANGSMITH_API_KEY у .env.
"""

from __future__ import annotations

import json

from langchain_core.tracers.base import BaseTracer

from guardrails import redact


class LocalTracer(BaseTracer):
    run_inline = True

    def __init__(self):
        super().__init__()
        self.traces: list[dict] = []

    def _persist_run(self, run) -> None:
        self.traces.append(self._dump(run))

    def _dump(self, run) -> dict:
        return {
            "name": run.name, "run_type": run.run_type,
            "duration_ms": round((run.end_time - run.start_time).total_seconds() * 1000, 1) if run.end_time else None,
            "error": (run.error or "").split("\n")[0][:200] or None,
            "output": redact(json.dumps(run.outputs, ensure_ascii=False, default=str))[0][:300],  # без персональних даних
            "children": [self._dump(child) for child in run.child_runs],
        }


def show(node: dict, depth: int = 0) -> None:
    print(f"{'  ' * depth}{node['name']} [{node['run_type']}] {node['duration_ms']} мс")
    for child in node["children"]:
        show(child, depth + 1)
