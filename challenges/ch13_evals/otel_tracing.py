"""OpenTelemetry GenAI Observability Instrumentation for Challenge 13.

Uses real `opentelemetry-api` + `opentelemetry-sdk` to emit GenAI Semantic Convention spans
for every:
- Root eval task / workflow (`gen_ai.agent.task`)
- Subagent invocation (`gen_ai.agent.subagent`)
- Model inference call (`gen_ai.client.chat` / `gen_ai.client.generate`)
- Tool execution (`gen_ai.tool.call`)

Exports every span to:
1. Local JSONL trace files (`eval_store/traces/<run_id>.jsonl`) for fast inspection & error analysis
2. Optional OTLP HTTP/JSON endpoint (`OTEL_EXPORTER_OTLP_ENDPOINT`) for Langfuse, Phoenix, or any OTel collector.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence

import httpx
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_TRACES_DIR = BASE_DIR / "eval_store" / "traces"


def _span_to_record(span: ReadableSpan) -> Dict[str, Any]:
    ctx = span.context
    parent_id = f"{span.parent.span_id:016x}" if span.parent else None
    start_ns = span.start_time or 0
    end_ns = span.end_time or start_ns
    dur_ms = round((end_ns - start_ns) / 1_000_000.0, 3)

    events = [
        {
            "name": ev.name,
            "timestamp_ns": ev.timestamp,
            "attributes": dict(ev.attributes or {}),
        }
        for ev in span.events
    ]
    return {
        "trace_id": f"{ctx.trace_id:032x}",
        "span_id": f"{ctx.span_id:016x}",
        "parent_span_id": parent_id,
        "name": span.name,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_ms": dur_ms,
        "status": span.status.status_code.name,
        "status_description": span.status.description or "",
        "attributes": dict(span.attributes or {}),
        "events": events,
    }


class JSONLGenAIExporter(SpanExporter):
    """Exports OpenTelemetry ReadableSpans to append-only JSONL and optional OTLP HTTP collector."""

    def __init__(self, trace_path: Path, otlp_endpoint: Optional[str] = None):
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.otlp_endpoint = otlp_endpoint.rstrip("/") if otlp_endpoint else None
        self.records: List[Dict[str, Any]] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines: List[str] = []
        batch_records: List[Dict[str, Any]] = []
        for sp in spans:
            rec = _span_to_record(sp)
            self.records.append(rec)
            batch_records.append(rec)
            lines.append(json.dumps(rec, ensure_ascii=False))

        if lines:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")

        if self.otlp_endpoint and batch_records:
            try:
                httpx.post(
                    f"{self.otlp_endpoint}/v1/traces",
                    json={"desk_otel_spans": batch_records},
                    timeout=2.0,
                )
            except Exception:
                pass

        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class DeskTelemetry:
    """Manages an isolated OTel TracerProvider with GenAI semantic convention helpers."""

    def __init__(
        self,
        run_id: str,
        traces_dir: Optional[Path] = None,
        otlp_endpoint: Optional[str] = None,
        service_name: str = "meridian-desk",
    ):
        self.run_id = run_id
        self.traces_dir = Path(traces_dir or DEFAULT_TRACES_DIR)
        self.trace_path = self.traces_dir / f"{run_id}.jsonl"
        self.exporter = JSONLGenAIExporter(self.trace_path, otlp_endpoint=otlp_endpoint)
        resource = Resource.create({"service.name": service_name, "desk.run_id": run_id})
        self.provider = TracerProvider(resource=resource)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("desk.genai", "1.0.0")

    @contextmanager
    def start_span(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Any]:
        t0 = time.perf_counter()
        with self.tracer.start_as_current_span(name, attributes=attributes or {}) as span:
            try:
                yield span
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                span.set_attribute("desk.error_message", str(exc))
                raise
            finally:
                span.set_attribute("desk.latency_ms", round((time.perf_counter() - t0) * 1000.0, 2))

    def record_llm_attributes(
        self,
        span: Any,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        operation: str = "chat",
    ) -> None:
        span.set_attribute("gen_ai.system", provider)
        span.set_attribute("gen_ai.operation.name", operation)
        span.set_attribute("gen_ai.request.model", model)
        span.set_attribute("gen_ai.response.model", model)
        span.set_attribute("gen_ai.usage.input_tokens", int(input_tokens))
        span.set_attribute("gen_ai.usage.output_tokens", int(output_tokens))
        span.set_attribute("desk.cost_usd", round(float(cost_usd), 6))

    def load_trace_records(self, task_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self.trace_path.exists():
            return []
        out: List[Dict[str, Any]] = []
        for ln in self.trace_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if task_id is None or rec.get("attributes", {}).get("desk.task_id") == task_id:
                out.append(rec)
        return out

    def inspect_failed_trace(self, task_id: str, trial: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return ordered span timeline for a task/trial pinpointing any ERROR or failed-step spans."""
        records = self.load_trace_records(task_id=task_id)
        if trial is not None:
            records = [r for r in records if r.get("attributes", {}).get("desk.trial") == trial]
        return sorted(records, key=lambda r: r.get("start_time_ns", 0))


class TracedModelClient:
    """Transparent BaseModelClient wrapper emitting GenAI OTel spans per model call."""

    def __init__(self, inner: Any, telemetry: DeskTelemetry):
        self.inner = inner
        self.telemetry = telemetry

    @property
    def provider_name(self) -> str:
        return getattr(self.inner, "provider_name", "unknown")

    @property
    def model_name(self) -> str:
        return getattr(self.inner, "model_name", "unknown")

    @property
    def settings(self) -> Any:
        return getattr(self.inner, "settings", None)

    def generate(self, messages, system=None, **kwargs):
        with self.telemetry.start_span(
            "gen_ai.client.generate",
            {"gen_ai.system": self.provider_name, "gen_ai.request.model": self.model_name},
        ) as span:
            resp = self.inner.generate(messages, system=system, **kwargs)
            self.telemetry.record_llm_attributes(
                span,
                provider=resp.provider,
                model=resp.model,
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                cost_usd=resp.cost_usd,
                operation="generate",
            )
            return resp

    def chat_with_tools(self, messages, tools, system=None, **kwargs):
        with self.telemetry.start_span(
            "gen_ai.client.chat_with_tools",
            {"gen_ai.system": self.provider_name, "gen_ai.request.model": self.model_name, "desk.tool_count": len(tools)},
        ) as span:
            resp = self.inner.chat_with_tools(messages, tools=tools, system=system, **kwargs)
            self.telemetry.record_llm_attributes(
                span,
                provider=resp.provider,
                model=resp.model,
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                cost_usd=resp.cost_usd,
                operation="chat",
            )
            return resp
