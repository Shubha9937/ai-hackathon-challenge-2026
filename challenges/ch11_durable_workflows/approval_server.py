"""Small HTTP Approval Endpoint for Challenge 11 (Interrupt & Resume over HTTP).

Exposes:
- GET  /runs/{run_id}           -> current workflow run status, step order, and state
- GET  /runs/{run_id}/timeline  -> chronological transition timeline
- POST /runs/{run_id}/decision  -> submits approve / reject / edit_amount and resumes workflow
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from challenges.ch11_durable_workflows.engine import DurableWorkflowEngine
from challenges.ch11_durable_workflows.refund_workflow import (
    RefundWorkflowConfig,
    build_refund_engine,
)


def make_approval_handler(engine_factory: Callable[[], DurableWorkflowEngine]):
    class ApprovalHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parts = [p for p in self.path.split("?", 1)[0].split("/") if p]
            if len(parts) == 2 and parts[0] == "runs":
                run_id = parts[1]
                try:
                    snap = engine_factory().get_run(run_id)
                    self._send_json(
                        200,
                        {
                            "run_id": snap.run_id,
                            "status": snap.status,
                            "current_step": snap.current_step,
                            "step_order": snap.step_order,
                            "state": snap.state,
                            "escalated": snap.escalated,
                        },
                    )
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                return

            if len(parts) == 3 and parts[0] == "runs" and parts[2] == "timeline":
                run_id = parts[1]
                try:
                    eng = engine_factory()
                    eng.get_run(run_id)
                    self._send_json(
                        200,
                        {
                            "run_id": run_id,
                            "timeline": eng.get_timeline(run_id),
                            "formatted": eng.format_timeline(run_id),
                        },
                    )
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            parts = [p for p in self.path.split("?", 1)[0].split("/") if p]
            if len(parts) == 3 and parts[0] == "runs" and parts[2] == "decision":
                run_id = parts[1]
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else "{}"
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError as exc:
                    self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                    return

                try:
                    eng = engine_factory()
                    snap = eng.resume(run_id, human_input=body)
                    self._send_json(
                        200,
                        {
                            "run_id": snap.run_id,
                            "status": snap.status,
                            "step_order": snap.step_order,
                            "refund_execution": snap.state.get("refund_execution"),
                            "notification": snap.state.get("notification"),
                        },
                    )
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    return ApprovalHandler


def create_approval_server(
    host: str = "127.0.0.1",
    port: int = 8766,
    engine_factory: Optional[Callable[[], DurableWorkflowEngine]] = None,
) -> ThreadingHTTPServer:
    factory = engine_factory or (lambda: build_refund_engine(RefundWorkflowConfig(use_llm=False)))
    return ThreadingHTTPServer((host, port), make_approval_handler(factory))
