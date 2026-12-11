"""Pure-stdlib ThreadingHTTPServer API for six-anvil cBN synthesis calibration."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from cbn_press_reduce.anvil_ingest.service import AnvilIngestService
from cbn_press_reduce.cycle_ledger.contracts import (
    InvalidatedBatchError,
    OptimisticLockError,
    RecipeMismatchError,
)
from cbn_press_reduce.cycle_ledger.service import CycleLedgerService
from cbn_press_reduce.press_verify.service import PressVerifyService

ROUTE_SPEC: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service and SQLite WAL health check"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP routes"},
    {"method": "POST", "path": "/api/press/cycles", "description": "Submit synthesis micro-batch"},
    {"method": "GET", "path": "/api/press/recipes", "description": "List synthesis recipe versions"},
    {"method": "POST", "path": "/api/press/rollback", "description": "Rollback or retract batch"},
    {"method": "GET", "path": "/api/press/verify", "description": "Fetch verification summary"},
    {"method": "POST", "path": "/api/press/predict", "description": "Version-pinned chamber pressure predictions"},
    {"method": "POST", "path": "/api/press/eligibility", "description": "Floor emit-eligibility gate for readings"},
    {"method": "GET", "path": "/api/press/commits", "description": "List currently-effective commits only"},
)


class PressApiApplication:
    """Testable HTTP request dispatcher backed by CycleLedgerService and PressVerifyService."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.ledger = CycleLedgerService(db_path=db_path)
        self.ingest = AnvilIngestService()
        self.verify = PressVerifyService(ledger=self.ledger, ingest=self.ingest)

    def close(self) -> None:
        """Release SQLite ledger resources."""
        self.ledger.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes | dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route a request directly and return (http_status_code, json_payload)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            snap = self.ledger.get_snapshot()
            return int(HTTPStatus.OK), {
                "status": "ok",
                "service": "cbn_press_reduce",
                "journal_mode": snap.journal_mode,
                "active_recipe_version": snap.active_recipe.version,
                "latest_ckpt_id": snap.latest_checkpoint.ckpt_id,
            }

        if verb == "GET" and path == "/routes":
            return int(HTTPStatus.OK), {"routes": list(ROUTE_SPEC)}

        if verb == "GET" and path == "/api/press/recipes":
            recipes = [r.to_dict() for r in self.ledger.list_recipes()]
            return int(HTTPStatus.OK), {"count": len(recipes), "recipes": recipes}

        if verb == "GET" and path == "/api/press/verify":
            audit = self.verify.get_verification_summary()
            return int(HTTPStatus.OK), audit.to_dict()

        if verb == "GET" and path == "/api/press/commits":
            from urllib.parse import parse_qs

            query = parse_qs(urlparse(raw_path).query)
            try:
                limit = int(query.get("limit", ["50"])[0])
            except ValueError:
                return int(HTTPStatus.BAD_REQUEST), {"error": "limit must be an integer"}
            commits = self.ledger.list_valid_commits(limit=max(1, min(limit, 1000)))
            return int(HTTPStatus.OK), {
                "count": len(commits),
                "commits": [c.to_dict() for c in commits],
            }

        if verb == "POST" and path == "/api/press/predict":
            return self._handle_predict(body)

        if verb == "POST" and path == "/api/press/eligibility":
            return self._handle_eligibility(body)

        if verb == "POST" and path == "/api/press/cycles":
            return self._handle_post_cycles(body)

        if verb == "POST" and path == "/api/press/rollback":
            return self._handle_post_rollback(body)

        return int(HTTPStatus.NOT_FOUND), {
            "error": "route_not_found",
            "method": verb,
            "path": path,
        }

    @staticmethod
    def _parse_json_body(body: bytes | dict[str, Any] | None) -> dict[str, Any]:
        if body is None:
            return {}
        if isinstance(body, dict):
            return body
        if not body.strip():
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request payload must be an object")
        return parsed

    def _handle_predict(
        self, body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json_body(body)
            raw_readings = payload.get("readings")
            if not isinstance(raw_readings, list) or not raw_readings:
                return int(HTTPStatus.BAD_REQUEST), {"error": "readings must be a non-empty list"}
            readings = self.ingest.parse_raw_records(raw_readings)
            cutoff_raw = payload.get("cutoff_ts")
            cutoff_ts = int(cutoff_raw) if cutoff_raw is not None else None
            micro_batch_size = int(payload.get("micro_batch_size", 8))
            result = self.verify.predictor.predict_batch(
                readings,
                cutoff_ts=cutoff_ts,
                micro_batch_size=micro_batch_size,
            )
            return int(HTTPStatus.OK), result.to_dict()
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}

    def _handle_eligibility(
        self, body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json_body(body)
            raw_readings = payload.get("readings")
            if not isinstance(raw_readings, list) or not raw_readings:
                return int(HTTPStatus.BAD_REQUEST), {"error": "readings must be a non-empty list"}
            readings = self.ingest.parse_raw_records(raw_readings)
            cutoff_raw = payload.get("cutoff_ts")
            cutoff_ts = int(cutoff_raw) if cutoff_raw is not None else None
            held = frozenset(str(k) for k in payload.get("held_batch_keys", ()))
            invalid = frozenset(str(k) for k in payload.get("invalid_batch_keys", ()))
            owner_raw = payload.get("sample_batch_owner", {})
            owner = {str(k): str(v) for k, v in dict(owner_raw).items()} if isinstance(owner_raw, dict) else {}
            result = self.verify.predictor.evaluate_eligibility(
                readings,
                cutoff_ts=cutoff_ts,
                held_batch_keys=held,
                invalid_batch_keys=invalid,
                sample_batch_owner=owner,
            )
            return int(HTTPStatus.OK), result.to_dict()
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}

    def _handle_post_cycles(
        self, body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json_body(body)
            batch_key = str(payload.get("batch_key", "")).strip()
            if not batch_key:
                return int(HTTPStatus.BAD_REQUEST), {"error": "batch_key is required"}
            raw_readings = payload.get("readings")
            if not isinstance(raw_readings, list) or not raw_readings:
                return int(HTTPStatus.BAD_REQUEST), {"error": "readings must be a non-empty list"}
            cutoff_raw = payload.get("cutoff_ts")
            cutoff_ts = int(cutoff_raw) if cutoff_raw is not None else None
            micro_batch_size = int(payload.get("micro_batch_size", 8))

            readings = self.ingest.parse_raw_records(raw_readings)
            result = self.verify.run_synthesis_batch(
                readings=readings,
                batch_key=batch_key,
                cutoff_ts=cutoff_ts,
                micro_batch_size=micro_batch_size,
            )
            status_code = int(HTTPStatus.OK) if result.status == "COMMITTED" else int(HTTPStatus.CONFLICT)
            return status_code, result.to_dict()
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}
        except (OptimisticLockError, RecipeMismatchError, InvalidatedBatchError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc)}

    def _handle_post_rollback(
        self, body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json_body(body)
            reason = str(payload.get("reason", "api_rollback"))
            if "batch_key" in payload and payload["batch_key"]:
                ckpt = self.ledger.retract_late_shard(str(payload["batch_key"]), reason=reason)
                return int(HTTPStatus.OK), {
                    "action": "retract_late_shard",
                    "batch_key": str(payload["batch_key"]),
                    "restored_checkpoint": ckpt.to_dict(),
                }
            if "ckpt_id" in payload and payload["ckpt_id"] is not None:
                ckpt = self.ledger.rollback_to_checkpoint(int(payload["ckpt_id"]), reason=reason)
                return int(HTTPStatus.OK), {
                    "action": "rollback_to_checkpoint",
                    "restored_checkpoint": ckpt.to_dict(),
                }
            return int(HTTPStatus.BAD_REQUEST), {
                "error": "Provide either batch_key or ckpt_id for rollback"
            }
        except KeyError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc)}
        except (ValueError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}


def create_server(
    host: str = "127.0.0.1",
    port: int = 18482,
    db_path: str | None = None,
) -> tuple[ThreadingHTTPServer, PressApiApplication]:
    """Build a ThreadingHTTPServer bound to host:port using the stdlib HTTP handler."""
    resolved_db = db_path or os.environ.get("CBN_PRESS_DB", ":memory:")
    app = PressApiApplication(db_path=resolved_db)

    class _PressHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            code, data = app.dispatch("GET", self.path)
            self._send_json(code, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            code, data = app.dispatch("POST", self.path, raw_body)
            self._send_json(code, data)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _PressHandler)
    return server, app
