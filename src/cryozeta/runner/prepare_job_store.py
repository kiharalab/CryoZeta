# Copyright (C) 2026 KiharaLab, Purdue University
# SPDX-License-Identifier: GPL-3.0-or-later

"""Durable local job history store and CZ_PROGRESS consumption."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any

from cryozeta.runner.prepare_jobs import JobRuntimeStatus, read_exit_code

JOB_STATES = ("running", "completed", "failed", "stopped", "interrupted")
TERMINAL_STATES = frozenset({"completed", "failed", "stopped", "interrupted"})

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_PROGRESS_RE = re.compile(r"(?:^|\s)CZ_PROGRESS(?:\s*:\s*|\s+)(\{.*\})\s*$")


def format_utc(ts: float) -> str:
    return (
        datetime.fromtimestamp(ts, tz=UTC)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def default_store_path() -> Path:
    if state_dir := os.environ.get("CRYOZETA_UI_STATE_DIR", "").strip():
        return Path(state_dir).expanduser().resolve() / "jobs.db"
    if xdg_state := os.environ.get("XDG_STATE_HOME", "").strip():
        return Path(xdg_state).expanduser().resolve() / "cryozeta" / "jobs.db"
    return Path.home() / ".local" / "state" / "cryozeta" / "jobs.db"


def _clean_number(value: Any, *, allow_zero: bool = True) -> int | float | None:
    if type(value) not in (int, float):
        return None
    if not math.isfinite(value):
        return None
    if allow_zero:
        if value < 0:
            return None
    elif value <= 0:
        return None
    return value


def _clean_timestamp(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return float(value)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            ts = datetime.fromisoformat(text).timestamp()
            return ts if math.isfinite(ts) and ts > 0 else None
        except ValueError:
            return None
    return None


def parse_progress_line(line: str) -> dict[str, Any] | None:
    """Parse a CZ_PROGRESS JSON line into a normalized event dict, or None."""
    cleaned = _ANSI_RE.sub("", line).strip()
    if "CZ_PROGRESS" not in cleaned:
        return None
    match = _PROGRESS_RE.search(cleaned)
    if match is None:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    raw_stage = payload.get("stage")
    if not isinstance(raw_stage, str) or not raw_stage.strip():
        return None
    stage = raw_stage.strip()

    raw_label = payload.get("label")
    label = (
        raw_label.strip() if isinstance(raw_label, str) and raw_label.strip() else stage
    )

    raw_completed = payload.get("completed")
    if raw_completed is None and "current" in payload:
        raw_completed = payload.get("current")
    completed = _clean_number(raw_completed, allow_zero=True)

    total = _clean_number(payload.get("total"), allow_zero=True)

    raw_unit = payload.get("unit")
    unit = raw_unit.strip() if isinstance(raw_unit, str) and raw_unit.strip() else None

    eta = _clean_number(payload.get("eta_seconds"), allow_zero=True)
    eta_seconds = round(float(eta), 2) if eta is not None else None

    timestamp = _clean_timestamp(payload.get("timestamp"))
    if timestamp is None:
        timestamp = _clean_timestamp(payload.get("ts"))

    return {
        "stage": stage,
        "label": label,
        "completed": completed,
        "total": total,
        "unit": unit,
        "eta_seconds": eta_seconds,
        "timestamp": timestamp,
    }


class ProgressTracker:
    """Tracks structured progress and computes per-stage ETA from observed completions."""

    def __init__(
        self,
        *,
        stage: str | None = None,
        progress: dict[str, Any] | None = None,
        anchor_key: tuple[str, str | None, int | float] | None = None,
        anchor_completed: int | float | None = None,
        anchor_ts: float | None = None,
        last_completed: int | float | None = None,
        last_ts: float | None = None,
        last_event_ts: float | None = None,
        stage_has_work: bool = False,
    ):
        self.stage = stage
        self.progress = progress
        self.anchor_key = anchor_key
        self.anchor_completed = anchor_completed
        self.anchor_ts = anchor_ts
        self.last_completed = last_completed
        self.last_ts = last_ts
        self.last_event_ts = last_event_ts
        self.stage_has_work = stage_has_work

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "progress": self.progress,
            "anchor_key": list(self.anchor_key)
            if self.anchor_key is not None
            else None,
            "anchor_completed": self.anchor_completed,
            "anchor_ts": self.anchor_ts,
            "last_completed": self.last_completed,
            "last_ts": self.last_ts,
            "last_event_ts": self.last_event_ts,
            "stage_has_work": self.stage_has_work,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ProgressTracker:
        if not isinstance(data, dict):
            return cls()
        raw_key = data.get("anchor_key")
        anchor_key = (
            (raw_key[0], raw_key[1], raw_key[2])
            if isinstance(raw_key, list) and len(raw_key) == 3
            else None
        )
        progress = data.get("progress")
        if not isinstance(progress, dict):
            progress = None
        return cls(
            stage=data.get("stage") if isinstance(data.get("stage"), str) else None,
            progress=progress,
            anchor_key=anchor_key,
            anchor_completed=data.get("anchor_completed"),
            anchor_ts=data.get("anchor_ts"),
            last_completed=data.get("last_completed"),
            last_ts=data.get("last_ts"),
            last_event_ts=_clean_timestamp(data.get("last_event_ts")),
            stage_has_work=bool(data.get("stage_has_work", False)),
        )

    def update(self, event: dict[str, Any], observed_at: float) -> None:
        stage = event["stage"]
        label = event["label"]
        completed = event["completed"]
        total = event["total"]
        unit = event["unit"]
        explicit_eta = event["eta_seconds"]
        timestamp = event["timestamp"]
        ts = timestamp if timestamp is not None else observed_at

        previous = self.progress or {}
        raw_stage_seconds = previous.get("stage_seconds")
        stage_seconds: dict[str, float | None] = (
            dict(raw_stage_seconds) if isinstance(raw_stage_seconds, dict) else {}
        )
        stage_started_at = _clean_timestamp(previous.get("stage_started_at"))

        is_skip_label = label.startswith("Skipped ")
        is_skip_complete = is_skip_label and completed == total and total is not None

        if stage != self.stage:
            if (
                self.stage is not None
                and stage_started_at is not None
                and timestamp is not None
            ):
                prev_secs = stage_seconds.get(self.stage)
                base_secs = (
                    float(prev_secs) if isinstance(prev_secs, (int, float)) else 0.0
                )
                stage_seconds[self.stage] = round(
                    base_secs + max(0.0, timestamp - stage_started_at), 6
                )
            self.stage_has_work = False
            stage_started_at = None if is_skip_complete else timestamp
        elif not is_skip_label and stage_started_at is None and timestamp is not None:
            stage_started_at = timestamp

        if is_skip_complete and not self.stage_has_work:
            stage_seconds.setdefault(stage, None)
            stage_started_at = None
        else:
            if not is_skip_label and completed is not None and completed > 0:
                self.stage_has_work = True
            if stage_started_at is not None and stage_seconds.get(stage) is None:
                stage_seconds.pop(stage, None)

        if timestamp is not None:
            self.last_event_ts = (
                max(self.last_event_ts, timestamp)
                if self.last_event_ts is not None
                else timestamp
            )

        self.stage = stage
        eta_seconds: float | None = explicit_eta

        if completed is not None and total is not None:
            key = (stage, unit, total)
            reset = (
                self.anchor_key != key
                or self.anchor_completed is None
                or self.anchor_ts is None
                or (self.last_completed is not None and completed < self.last_completed)
            )
            if reset:
                self.anchor_key = key
                self.anchor_completed = completed
                self.anchor_ts = ts
                self.last_completed = completed
                self.last_ts = ts
                if eta_seconds is None:
                    eta_seconds = 0.0 if completed >= total else None
            else:
                prev_eta = (
                    self.progress.get("eta_seconds")
                    if self.progress is not None
                    else None
                )
                if completed >= total:
                    if eta_seconds is None:
                        eta_seconds = 0.0
                elif ts <= self.anchor_ts:
                    if completed > self.anchor_completed:
                        # Multiple updates arrived in the same instant without
                        # embedded timestamps; advance the anchor so future
                        # deltas measure real elapsed time.
                        self.anchor_completed = completed
                        self.anchor_ts = ts
                    if eta_seconds is None:
                        eta_seconds = None
                elif completed > self.anchor_completed:
                    if eta_seconds is None:
                        delta_completed = float(completed - self.anchor_completed)
                        delta_t = float(ts - self.anchor_ts)
                        remaining = max(0.0, float(total - completed))
                        rate = delta_completed / delta_t
                        eta_seconds = round(remaining / rate, 2) if rate > 0 else None
                else:
                    if eta_seconds is None:
                        eta_seconds = prev_eta
                self.last_completed = completed
                self.last_ts = ts
        else:
            self.anchor_key = None
            self.anchor_completed = None
            self.anchor_ts = None
            self.last_completed = None
            self.last_ts = None

        self.progress = {
            "stage": stage,
            "label": label,
            "completed": completed,
            "total": total,
            "unit": unit,
            "eta_seconds": eta_seconds,
            "stage_seconds": stage_seconds,
            "stage_started_at": stage_started_at,
        }

    def finalize(self, state: str, finished_ts: float | None = None) -> bool:
        """Freeze stage timing and adjust ETA when a job ends."""
        if self.progress is None:
            return False
        completed = self.progress.get("completed")
        total = self.progress.get("total")
        if (
            state == "completed"
            and completed is not None
            and total is not None
            and completed >= total
        ):
            target_eta = 0.0
        else:
            target_eta = None
        updated = {**self.progress, "eta_seconds": target_eta}
        stage_started_at = _clean_timestamp(updated.get("stage_started_at"))
        if stage_started_at is not None:
            if self.stage is not None and finished_ts is not None:
                end_ts = (
                    max(finished_ts, self.last_event_ts)
                    if self.last_event_ts is not None
                    else finished_ts
                )
                raw_stage_seconds = updated.get("stage_seconds")
                stage_seconds = (
                    dict(raw_stage_seconds)
                    if isinstance(raw_stage_seconds, dict)
                    else {}
                )
                prev_secs = stage_seconds.get(self.stage)
                base_secs = (
                    float(prev_secs) if isinstance(prev_secs, (int, float)) else 0.0
                )
                stage_seconds[self.stage] = round(
                    base_secs + max(0.0, end_ts - stage_started_at), 6
                )
                updated["stage_seconds"] = stage_seconds
            updated["stage_started_at"] = None
        if updated == self.progress:
            return False
        self.progress = updated
        return True

    def consume_log(
        self,
        log_path: Path,
        offset: int,
        *,
        running: bool,
        now: float,
    ) -> tuple[int, bool]:
        """Read newly appended bytes from log_path and apply CZ_PROGRESS lines."""
        try:
            size = log_path.stat().st_size
        except OSError:
            return offset, False

        start_offset = 0 if size < offset else offset
        if size == start_offset:
            return start_offset, start_offset != offset

        changed = start_offset != offset
        new_offset = start_offset
        try:
            with log_path.open("rb") as stream:
                stream.seek(start_offset)
                while line := stream.readline():
                    if running and not line.endswith(b"\n"):
                        break
                    new_offset = stream.tell()
                    decoded = line.decode("utf-8", errors="replace")
                    for part in decoded.splitlines():
                        event = parse_progress_line(part)
                        if event is not None:
                            self.update(event, observed_at=now)
                            changed = True
        except OSError:
            return offset, False

        return new_offset, changed or new_offset != offset


@dataclass(frozen=True)
class JobRecord:
    session: str
    state: str
    created_at: str
    created_ts: float
    finished_at: str | None
    output_dir: str
    log_path: str
    exit_file: str | None
    workspace: str | None
    runner_id: str | None
    exit_code: int | None
    stop_requested: bool
    stage: str | None
    progress: dict[str, Any] | None
    progress_offset: int
    progress_tracker: dict[str, Any] | None
    input_entries: list[dict[str, Any]] | None = None
    result_manifest: dict[str, dict[str, Any]] | None = None

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "session": self.session,
            "state": self.state,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "output_dir": self.output_dir,
            "stage": self.stage,
            "progress": self.progress,
        }

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "running": self.state == "running",
            **self.to_api_dict(),
        }


class JobStore:
    """Thread-safe SQLite-backed durable store for browser-launched CryoZeta jobs."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        clock: Callable[[], float] | None = None,
        read_only: bool = False,
    ):
        self.db_path = Path(db_path) if db_path is not None else default_store_path()
        self.read_only = read_only
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or time.time
        self._lock = RLock()
        self._closed = False
        self._manifest_cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._preview_maps: dict[str, dict[str, Any]] = {}
        database = str(self.db_path)
        if read_only:
            database = ":memory:"
            if self.db_path.exists():
                database = self.db_path.resolve().as_uri() + "?mode=ro"
        self._conn = sqlite3.connect(
            database, uri=read_only, timeout=5.0, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        if read_only and database != ":memory:":
            return
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    session TEXT NOT NULL UNIQUE,
                    state TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    finished_at TEXT,
                    output_dir TEXT NOT NULL,
                    log_path TEXT NOT NULL,
                    exit_file TEXT,
                    workspace TEXT,
                    runner_id TEXT,
                    exit_code INTEGER,
                    stop_requested INTEGER NOT NULL DEFAULT 0,
                    stage TEXT,
                    progress_json TEXT,
                    progress_offset INTEGER NOT NULL DEFAULT 0,
                    progress_tracker_json TEXT,
                    input_entries_json TEXT,
                    result_manifest_json TEXT
                )
                """
            )
            existing_columns = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            for col_name, col_type in (
                ("input_entries_json", "TEXT"),
                ("result_manifest_json", "TEXT"),
            ):
                if col_name not in existing_columns:
                    self._conn.execute(
                        f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}"
                    )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs (created_ts DESC, seq DESC)"
            )
            self._conn.commit()
            if read_only:
                self._conn.execute("PRAGMA query_only=ON")

    def _row_to_record(self, row: sqlite3.Row) -> JobRecord:
        progress = json.loads(row["progress_json"]) if row["progress_json"] else None
        tracker = (
            json.loads(row["progress_tracker_json"])
            if row["progress_tracker_json"]
            else None
        )
        keys = set(row.keys())
        raw_input_entries = (
            row["input_entries_json"] if "input_entries_json" in keys else None
        )
        input_entries = json.loads(raw_input_entries) if raw_input_entries else None
        raw_manifest = (
            row["result_manifest_json"] if "result_manifest_json" in keys else None
        )
        result_manifest = json.loads(raw_manifest) if raw_manifest else None
        return JobRecord(
            session=row["session"],
            state=row["state"],
            created_at=row["created_at"],
            created_ts=row["created_ts"],
            finished_at=row["finished_at"],
            output_dir=row["output_dir"],
            log_path=row["log_path"],
            exit_file=row["exit_file"],
            workspace=row["workspace"],
            runner_id=row["runner_id"],
            exit_code=row["exit_code"],
            stop_requested=bool(row["stop_requested"]),
            stage=row["stage"],
            progress=progress,
            progress_offset=int(row["progress_offset"]),
            progress_tracker=tracker,
            input_entries=input_entries,
            result_manifest=result_manifest,
        )

    def _get_locked(self, session: str) -> JobRecord | None:
        row = self._conn.execute(
            "SELECT * FROM jobs WHERE session = ?", (session,)
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def create_job(
        self,
        session: str,
        output_dir: Path | str,
        log_path: Path | str,
        *,
        exit_file: Path | str | None = None,
        workspace: str | None = None,
        runner_id: str | None = None,
        input_entries: list[dict[str, Any]] | None = None,
    ) -> JobRecord:
        now = float(self._clock())
        created_at = format_utc(now)
        input_entries_json = (
            json.dumps(input_entries) if input_entries is not None else None
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    session, state, created_at, created_ts, finished_at,
                    output_dir, log_path, exit_file, workspace, runner_id,
                    exit_code, stop_requested, stage, progress_json,
                    progress_offset, progress_tracker_json,
                    input_entries_json, result_manifest_json
                )
                VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, NULL, 0, NULL, NULL, 0, NULL, ?, NULL)
                """,
                (
                    session,
                    "running",
                    created_at,
                    now,
                    str(output_dir),
                    str(log_path),
                    str(exit_file) if exit_file is not None else None,
                    workspace,
                    runner_id,
                    input_entries_json,
                ),
            )
            self._conn.commit()
            record = self._get_locked(session)
            assert record is not None
            return record

    def save_result_manifest(
        self, session: str, manifest: dict[str, dict[str, Any]]
    ) -> None:
        """Store the issued per-job result manifest in memory and SQLite."""
        with self._lock:
            self._manifest_cache[session] = dict(manifest)
            if self._closed or self.read_only:
                return
            self._conn.execute(
                "UPDATE jobs SET result_manifest_json = ? WHERE session = ?",
                (json.dumps(manifest), session),
            )
            self._conn.commit()

    def get_result_manifest(self, session: str) -> dict[str, dict[str, Any]] | None:
        """Return the issued per-job result manifest for session, or None."""
        with self._lock:
            if session in self._manifest_cache:
                return dict(self._manifest_cache[session])
            if self._closed:
                return None
            record = self._get_locked(session)
            if record is None or record.result_manifest is None:
                return None
            self._manifest_cache[session] = dict(record.result_manifest)
            return dict(record.result_manifest)

    def register_preview_map(self, map_id: str, entry: dict[str, Any]) -> None:
        """Record an opaque scoped server map preview ID for this server instance."""
        with self._lock:
            self._preview_maps[map_id] = dict(entry)

    def get_preview_map(self, map_id: str) -> dict[str, Any] | None:
        """Look up a previously issued opaque scoped server map preview ID."""
        with self._lock:
            entry = self._preview_maps.get(map_id)
            return dict(entry) if entry is not None else None

    def get_job(self, session: str) -> JobRecord | None:
        with self._lock:
            return self._get_locked(session)

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_ts DESC, seq DESC"
            ).fetchall()
            return [self._row_to_record(row) for row in rows]

    def mark_stop_requested(self, session: str) -> JobRecord | None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET stop_requested = 1 WHERE session = ? AND state = 'running'",
                (session,),
            )
            self._conn.commit()
            return self._get_locked(session)

    def clear_stop_requested(self, session: str) -> JobRecord | None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET stop_requested = 0 WHERE session = ? AND state = 'running'",
                (session,),
            )
            self._conn.commit()
            return self._get_locked(session)

    def _resolve_missing_runtime(self, record: JobRecord) -> tuple[str, int | None]:
        if record.stop_requested:
            return "stopped", None
        if record.exit_file:
            code = read_exit_code(Path(record.exit_file))
            if code is not None:
                return ("completed" if code == 0 else "failed"), code
        return "interrupted", None

    def reconcile_job(
        self,
        session: str,
        *,
        inspect_fn: Callable[[JobRecord], JobRuntimeStatus | None] | None = None,
        runner_id: str | None = None,
    ) -> JobRecord | None:
        with self._lock:
            initial = self._get_locked(session)
            if initial is None:
                return None

        if self.read_only:
            return initial

        runtime: JobRuntimeStatus | None = None
        if initial.state == "running" and inspect_fn is not None:
            if runner_id is None or initial.runner_id == runner_id:
                runtime = inspect_fn(initial)

        now = float(self._clock())
        with self._lock:
            current = self._get_locked(session)
            if current is None:
                return None

            new_state = current.state
            new_exit_code = current.exit_code
            new_finished_at = current.finished_at

            if current.state == "running":
                if runtime is None:
                    new_state, new_exit_code = self._resolve_missing_runtime(current)
                elif current.stop_requested and runtime.state != "running":
                    new_state = "stopped"
                    new_exit_code = runtime.exit_code
                else:
                    new_state = runtime.state
                    new_exit_code = runtime.exit_code

                if new_state != "running":
                    finished_ts = now
                    if new_exit_code is not None and current.exit_file:
                        with suppress(OSError):
                            exit_ts = Path(current.exit_file).stat().st_mtime
                            if current.created_ts <= exit_ts <= now:
                                finished_ts = exit_ts
                    new_finished_at = format_utc(finished_ts)

            is_running = new_state == "running"
            tracker = ProgressTracker.from_dict(current.progress_tracker)
            new_offset, log_changed = tracker.consume_log(
                Path(current.log_path),
                current.progress_offset,
                running=is_running,
                now=now,
            )

            finalized_changed = False
            if not is_running and (
                current.state == "running"
                or log_changed
                or tracker.progress is not None
            ):
                finalized_changed = tracker.finalize(
                    new_state, _clean_timestamp(new_finished_at)
                )

            needs_write = (
                new_state != current.state
                or new_exit_code != current.exit_code
                or new_finished_at != current.finished_at
                or log_changed
                or finalized_changed
                or new_offset != current.progress_offset
            )
            if not needs_write:
                return current

            progress_json = (
                json.dumps(tracker.progress) if tracker.progress is not None else None
            )
            tracker_json = (
                json.dumps(tracker.to_dict())
                if tracker.stage is not None or tracker.progress is not None
                else None
            )
            self._conn.execute(
                """
                UPDATE jobs
                SET state = ?, finished_at = ?, exit_code = ?,
                    stage = ?, progress_json = ?, progress_offset = ?,
                    progress_tracker_json = ?
                WHERE session = ?
                """,
                (
                    new_state,
                    new_finished_at,
                    new_exit_code,
                    tracker.stage,
                    progress_json,
                    new_offset,
                    tracker_json,
                    session,
                ),
            )
            self._conn.commit()
            return self._get_locked(session)

    def reconcile_all(
        self,
        *,
        inspect_fn: Callable[[JobRecord], JobRuntimeStatus | None] | None = None,
        runner_id: str | None = None,
    ) -> list[JobRecord]:
        with self._lock:
            sessions = [
                row["session"]
                for row in self._conn.execute(
                    "SELECT session FROM jobs ORDER BY created_ts DESC, seq DESC"
                ).fetchall()
            ]
        results: list[JobRecord] = []
        for session in sessions:
            record = self.reconcile_job(
                session,
                inspect_fn=inspect_fn,
                runner_id=runner_id,
            )
            if record is not None:
                results.append(record)
        return results

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()
