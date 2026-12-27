"""Persistent local history for reproducing Answer Agent failures."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter
from uuid import uuid4

from app.models import AskRequest, AskResponse


class QueryHistoryStore:
    """Append-only JSONL store that survives server restarts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = Lock()

    @staticmethod
    def start_timer() -> float:
        return perf_counter()

    @staticmethod
    def elapsed_ms(started_at: float) -> int:
        return round((perf_counter() - started_at) * 1000)

    def append_success(
        self,
        request: AskRequest,
        response: AskResponse,
        *,
        elapsed_ms: int,
    ) -> dict:
        record = self._base_record(request, elapsed_ms)
        record.update(
            {
                "outcome": "success",
                "response": response.model_dump(mode="json"),
            }
        )
        self._append(record)
        return record

    def append_error(
        self,
        request: AskRequest,
        *,
        error_type: str,
        detail: str,
        elapsed_ms: int,
    ) -> dict:
        record = self._base_record(request, elapsed_ms)
        record.update(
            {
                "outcome": "error",
                "error": {"type": error_type, "detail": detail},
            }
        )
        self._append(record)
        return record

    def recent(self, limit: int = 50) -> list[dict]:
        if not self.path.exists():
            return []
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        records = []
        for line in lines:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # A malformed historical line must not make the debug endpoint unusable.
                continue
        return records[-limit:][::-1]

    def recent_for_document(self, document_id: str, limit: int = 50) -> list[dict]:
        return [
            record
            for record in self.recent(5000)
            if record.get("outcome") == "success"
            and record.get("request", {}).get("document_id") == document_id
        ][:limit]

    def clear_for_document(self, document_id: str) -> int:
        """Remove records belonging to one document while preserving other history."""
        with self._lock:
            if not self.path.exists():
                return 0
            removed = 0
            retained = []
            for line in self.path.read_text(encoding="utf-8").splitlines(keepends=True):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    retained.append(line)
                    continue
                if isinstance(record, dict) and (
                    record.get("document_id") == document_id
                    or (record.get("request") or {}).get("document_id") == document_id
                ):
                    removed += 1
                else:
                    retained.append(line)

            if removed:
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="",
                    dir=self.path.parent, delete=False,
                ) as handle:
                    temporary_path = Path(handle.name)
                    handle.writelines(retained)
                try:
                    temporary_path.replace(self.path)
                finally:
                    temporary_path.unlink(missing_ok=True)
            return removed

    def append_feedback(
        self,
        history_id: str,
        *,
        document_id: str,
        rating: str,
        note: str = "",
        expected_answer: str = "",
    ) -> dict:
        record = {
            "id": uuid4().hex,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "record_type": "feedback",
            "history_id": history_id,
            "document_id": document_id,
            "rating": rating,
            "note": note,
            "expected_answer": expected_answer,
        }
        self._append(record)
        return record

    def export_bytes(self) -> bytes:
        if not self.path.exists():
            return b""
        with self._lock:
            return self.path.read_bytes()

    def _base_record(self, request: AskRequest, elapsed_ms: int) -> dict:
        return {
            "id": uuid4().hex,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "elapsed_ms": elapsed_ms,
            "request": request.model_dump(mode="json"),
        }

    def _append(self, record: dict) -> None:
        payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(payload + "\n")
