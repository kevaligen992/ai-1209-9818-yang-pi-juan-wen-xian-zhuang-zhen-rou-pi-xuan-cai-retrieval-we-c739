"""Stdlib ThreadingHTTPServer REST API for archival vellum leather ranking."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .acid_skin_guard.contracts import AcidSkinGuardError, StaleShardVersionError
from .archive_shard_sum.contracts import ArchiveShardSumError
from .binding_rank_acc.contracts import BindingRankAccError, StaleRankerVersionError
from .curate_ckpt_store.contracts import CurateStoreError, OptimisticConcurrencyError
from .folio_query_batch.contracts import FolioQueryBatchError
from .pipeline import VellumLeatherRankPipeline
from .tannage_feat_norm.contracts import TannageNormError

ROUTE_TABLE = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active checkpoint health"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {
        "method": "GET",
        "path": "/api/v1/vellum/versions",
        "summary": "Inspect active version, version history, and acid quarantine holds",
    },
    {
        "method": "POST",
        "path": "/api/v1/vellum/rank-commit",
        "summary": "Submit archival hide candidates for shard-invariant ranking and checkpoint commit",
    },
    {
        "method": "POST",
        "path": "/api/v1/vellum/rollback",
        "summary": "Roll back checkpoint version and advance generation fence",
    },
    {
        "method": "POST",
        "path": "/api/v1/vellum/retract",
        "summary": "Retract a late or defective depot shard with exact rational subtraction",
    },
)


class VellumHttpApp:
    """Framework-free request dispatcher wrapping VellumLeatherRankPipeline."""

    def __init__(self, pipeline: VellumLeatherRankPipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> VellumLeatherRankPipeline:
        return self._pipeline

    def _decode_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON request body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON request body must be an object")
        return decoded

    def handle_request(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path pair to domain handlers and map errors to status codes."""
        parsed_path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()

        try:
            if verb == "GET" and parsed_path == "/healthz":
                active = self._pipeline.store.get_active_checkpoint()
                return (
                    int(HTTPStatus.OK),
                    {
                        "status": "ok",
                        "service": "vellum-leather-rank",
                        "active_version": active.version_id,
                        "active_generation": active.generation,
                        "journal_mode": self._pipeline.store.journal_mode(),
                    },
                )

            if verb == "GET" and parsed_path == "/routes":
                return (int(HTTPStatus.OK), {"routes": list(ROUTE_TABLE)})

            if verb == "GET" and parsed_path == "/api/v1/vellum/versions":
                return (int(HTTPStatus.OK), self._pipeline.get_versions_snapshot())

            if verb == "POST" and parsed_path == "/api/v1/vellum/rank-commit":
                payload = self._decode_json(body)
                result = self._pipeline.submit_rank_commit(payload)
                return (int(HTTPStatus.OK), result)

            if verb == "POST" and parsed_path == "/api/v1/vellum/rollback":
                payload = self._decode_json(body)
                if "target_version_id" not in payload:
                    raise ValueError("target_version_id is required")
                target_ver = int(payload["target_version_id"])
                exp_ver = (
                    int(payload["expected_version"])
                    if payload.get("expected_version") is not None
                    else None
                )
                result = self._pipeline.rollback_version(
                    target_version_id=target_ver,
                    expected_version=exp_ver,
                )
                return (int(HTTPStatus.OK), result)

            if verb == "POST" and parsed_path == "/api/v1/vellum/retract":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                depot_id = str(payload.get("depot_id", "")).strip()
                if not batch_key or not depot_id:
                    raise ValueError("batch_key and depot_id are required")
                result = self._pipeline.retract_late_depot(
                    batch_key=batch_key,
                    depot_id=depot_id,
                )
                return (int(HTTPStatus.OK), result)

            return (
                int(HTTPStatus.NOT_FOUND),
                {"error": "not_found", "path": parsed_path, "method": verb},
            )

        except (
            OptimisticConcurrencyError,
            StaleRankerVersionError,
            StaleShardVersionError,
        ) as exc:
            return (
                int(HTTPStatus.CONFLICT),
                {"error": "version_conflict", "detail": str(exc)},
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            FolioQueryBatchError,
            TannageNormError,
            ArchiveShardSumError,
            BindingRankAccError,
            AcidSkinGuardError,
            CurateStoreError,
        ) as exc:
            return (
                int(HTTPStatus.BAD_REQUEST),
                {"error": "bad_request", "detail": str(exc)},
            )


def create_http_server(
    host: str,
    port: int,
    pipeline: VellumLeatherRankPipeline,
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer bound to host:port using VellumHttpApp."""
    app = VellumHttpApp(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = app.handle_request("GET", self.path, b"")
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, payload = app.handle_request("POST", self.path, raw_body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
