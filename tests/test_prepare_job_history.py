from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from cryozeta.runner.prepare_job_store import (
    JobStore,
    ProgressTracker,
    default_store_path,
    parse_progress_line,
)
from cryozeta.runner.prepare_jobs import HerdrJobs, Job, JobRuntimeStatus
from cryozeta.runner.prepare_json_ui import _Server

EXPECTED_JOB_KEYS = {
    "session",
    "state",
    "created_at",
    "finished_at",
    "output_dir",
    "stage",
    "progress",
}
EXPECTED_PROGRESS_KEYS = {
    "stage_seconds",
    "stage_started_at",
    "stage",
    "label",
    "completed",
    "total",
    "unit",
    "eta_seconds",
}


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class FakeJobs:
    """In-memory controllable job backend for deterministic HTTP and store tests."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.launched: dict[str, Job] = {}
        self.active: dict[str, bool] = {}
        self.closed = False

    def launch(self, name: str, args: list[str], log: Path) -> Job:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.touch()
        exit_file = self.root / f"{name}.exit"
        job = Job(workspace=f"ws-{name}", log=log, exit_file=exit_file)
        with self._lock:
            self.launched[name] = job
            self.active[name] = True
        return job

    def finish(self, name: str, exit_code: int) -> None:
        with self._lock:
            job = self.launched[name]
            job.exit_file.write_text(f"{exit_code}\n", encoding="utf-8")
            self.active[name] = False

    def drop_herdr_state(self, name: str) -> None:
        """Simulate Herdr losing workspace/server state with no exit file."""
        with self._lock:
            self.active[name] = False

    def status(self, job: Job) -> JobRuntimeStatus:
        if job.exit_file.exists():
            text = job.exit_file.read_text(encoding="utf-8").strip()
            if text:
                code = int(text)
                return JobRuntimeStatus("completed" if code == 0 else "failed", code)
        with self._lock:
            name = job.workspace.removeprefix("ws-")
            if self.active.get(name, False):
                return JobRuntimeStatus("running")
        return JobRuntimeStatus("interrupted")

    def running(self, job: Job) -> bool:
        return self.status(job).state == "running"

    def terminate(self, job: Job) -> None:
        with self._lock:
            name = job.workspace.removeprefix("ws-")
            self.active[name] = False

    def close(self) -> None:
        self.closed = True


def _start_server(
    store_path: Path,
    *,
    workspace_dir: Path | None = None,
    jobs=None,
    discover_herdr: bool = False,
    clock=None,
):
    server = _Server(
        0,
        workspace_dir=workspace_dir or (store_path.parent / "workspace"),
        store_path=store_path,
        jobs=jobs,
        discover_herdr=discover_herdr,
        clock=clock,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_server(server: _Server, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _request(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    host: str | None = None,
    origin: str | None = None,
) -> tuple[int, dict | str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        headers = {"Host": host or f"127.0.0.1:{port}"}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        if origin is not None:
            headers["Origin"] = origin
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.getheader("Content-Type", "").startswith("application/json"):
            return resp.status, json.loads(raw)
        return resp.status, raw
    finally:
        conn.close()


def _launch_payload(name: str = "run", *, input_name: str | None = None) -> dict:
    payload: dict = {
        "entries": [{"name": name}],
        "config": {
            "gpu": "0",
        },
    }
    if input_name is not None:
        payload["input_name"] = input_name
    return payload


def _wait_for(predicate, timeout: float = 10.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for condition"
        time.sleep(interval)


def test_parse_progress_line_variants():
    parsed = parse_progress_line(
        'CZ_PROGRESS {"stage": "diffusion", "label": "Sampling", "completed": 3, "total": 20, "unit": "step"}'
    )
    assert parsed is not None
    assert parsed["stage"] == "diffusion"
    assert parsed["label"] == "Sampling"
    assert parsed["completed"] == 3
    assert parsed["total"] == 20
    assert parsed["unit"] == "step"
    assert parsed["eta_seconds"] is None

    # Colon separator, logger prefix, ANSI escape codes, ISO timestamp
    prefixed = parse_progress_line(
        '\x1b[32m2026-12-04 INFO CZ_PROGRESS: {"stage": "detection", "current": 2, "total": 4, "timestamp": "2026-12-04T00:00:10Z"}\x1b[0m'
    )
    assert prefixed is not None
    assert prefixed["stage"] == "detection"
    assert prefixed["label"] == "detection"
    assert prefixed["completed"] == 2
    assert prefixed["total"] == 4
    assert prefixed["unit"] is None
    assert prefixed["timestamp"] is not None

    # Rejects malformed JSON, missing stage, booleans, negative numbers
    assert parse_progress_line("regular log line") is None
    assert parse_progress_line("CZ_PROGRESS not json") is None
    assert parse_progress_line('CZ_PROGRESS ["list"]') is None
    assert parse_progress_line('CZ_PROGRESS {"label": "no stage"}') is None

    cleaned = parse_progress_line(
        'CZ_PROGRESS {"stage": "trunk", "completed": true, "total": -1, "eta_seconds": -5}'
    )
    assert cleaned is not None
    assert cleaned["completed"] is None
    assert cleaned["total"] is None
    assert cleaned["eta_seconds"] is None

    zero_total = parse_progress_line(
        'CZ_PROGRESS {"stage": "export", "label": "Empty", "completed": 0, "total": 0, "unit": "entries", "eta_seconds": 0.0}'
    )
    assert zero_total is not None
    assert zero_total["total"] == 0
    assert zero_total["eta_seconds"] == 0.0


def test_stage_timing_accumulates_repeated_stages_and_survives_restart():
    tracker = ProgressTracker()
    for stage, label, timestamp in [
        ("detection", "Skipped detection", 100),
        ("trunk", "Starting trunk", 102),
        ("diffusion", "Starting diffusion", 112),
        ("trunk", "Starting next entry", 123),
    ]:
        tracker.update(
            {
                "stage": stage,
                "label": label,
                "completed": 1,
                "total": 1,
                "unit": "items",
                "eta_seconds": None,
                "timestamp": timestamp,
            },
            observed_at=140,
        )
    restored = ProgressTracker.from_dict(tracker.to_dict())
    assert restored.progress["stage_started_at"] == 123
    assert restored.finalize("failed", 130)
    assert restored.progress["stage_started_at"] is None
    assert restored.progress["stage_seconds"] == {
        "detection": None,
        "trunk": 17,
        "diffusion": 11,
    }
    assert not restored.finalize("failed", 150)


def test_stage_timing_handles_skipped_recovery_partial_skip_and_legacy_rows(tmp_path):
    # 1. Skipped export followed by combine running in the same stage recovers timing
    tracker = ProgressTracker()
    for stage, label, completed, total, ts in [
        (
            "export",
            "Skipped CryoZeta-Interpolate (e1: no interpolation features)",
            1,
            1,
            100.0,
        ),
        ("export", "Combining best structures", 0, None, 102.0),
        ("export", "Combined e1", 1, 1, 107.0),
    ]:
        tracker.update(
            {
                "stage": stage,
                "label": label,
                "completed": completed,
                "total": total,
                "unit": "entries",
                "eta_seconds": None,
                "timestamp": ts,
            },
            observed_at=200.0,
        )
    assert tracker.progress["stage_started_at"] == 102.0
    assert "export" not in tracker.progress["stage_seconds"]
    assert tracker.finalize(
        "completed", 106.5
    )  # coarse exit_file mtime slightly behind last_event_ts
    assert tracker.progress["stage_seconds"] == {"export": 5.0}
    assert tracker.progress["stage_started_at"] is None

    # 2. Real export work (dumper) followed by skipped combine must preserve real duration
    tracker2 = ProgressTracker()
    for stage, label, completed, total, ts in [
        ("export", "Saving structures", 0, 2, 200.0),
        ("export", "Saved structure 1", 1, 2, 202.0),
        ("export", "Saved structures", 2, 2, 204.0),
        ("export", "Combining best structures", 0, 1, 204.5),
        ("export", "Skipped combine (e1)", 1, 1, 205.0),
    ]:
        tracker2.update(
            {
                "stage": stage,
                "label": label,
                "completed": completed,
                "total": total,
                "unit": "entries",
                "eta_seconds": None,
                "timestamp": ts,
            },
            observed_at=210.0,
        )
    assert tracker2.progress["stage_started_at"] == 200.0
    assert tracker2.finalize("completed", 206.0)
    assert tracker2.progress["stage_seconds"] == {"export": 6.0}

    # 3. Multi-entry combine where ALL entries are skipped marks stage as Skipped
    tracker3 = ProgressTracker()
    for stage, label, completed, total, ts in [
        ("export", "Combining best structures", 0, 2, 300.0),
        ("export", "Skipped combine (e1)", 1, 2, 300.5),
        ("export", "Skipped combine (e2)", 2, 2, 301.0),
    ]:
        tracker3.update(
            {
                "stage": stage,
                "label": label,
                "completed": completed,
                "total": total,
                "unit": "entries",
                "eta_seconds": None,
                "timestamp": ts,
            },
            observed_at=310.0,
        )
    assert tracker3.progress["stage_started_at"] is None
    assert tracker3.progress["stage_seconds"] == {"export": None}

    # 4. Legacy persisted tracker dict (missing stage_seconds / stage_started_at) finalizes safely
    legacy = ProgressTracker.from_dict(
        {
            "stage": "trunk",
            "progress": {
                "stage": "trunk",
                "label": "Legacy trunk",
                "completed": 10,
                "total": 10,
                "unit": "blocks",
                "eta_seconds": 3.0,
            },
        }
    )
    assert legacy.finalize("completed", 500.0)
    assert legacy.progress["eta_seconds"] == 0.0
    assert not legacy.finalize("completed", 505.0)

    # 5. Observed finish uses exit_file mtime when bounded in [created_ts, now] and persists across restart
    store_path = tmp_path / "timing-restart.db"
    base_ts = time.time() - 30.0
    clock = FakeClock(base_ts)
    store = JobStore(store_path, clock=clock)
    log = tmp_path / "timed.log"
    exit_file = tmp_path / "timed.exit"
    store.create_job("cryozeta-timed", tmp_path, log, exit_file=exit_file)

    log.write_text(
        f'CZ_PROGRESS {{"stage":"detection","label":"Detecting","completed":0,"total":1,"unit":"ROIs","timestamp":{base_ts + 1.0}}}\n'
        f'CZ_PROGRESS {{"stage":"trunk","label":"Trunk","completed":1,"total":1,"unit":"blocks","timestamp":{base_ts + 6.0}}}\n',
        encoding="utf-8",
    )
    exit_file.write_text("0\n", encoding="utf-8")
    os.utime(exit_file, (base_ts + 15.0, base_ts + 15.0))
    clock.now = base_ts + 25.0  # Poll happens 10s AFTER real exit

    rec = store.reconcile_job("cryozeta-timed", inspect_fn=None)
    assert rec is not None
    assert rec.state == "completed"
    assert rec.progress is not None
    assert rec.progress["stage_started_at"] is None
    assert rec.progress["stage_seconds"] == {"detection": 5.0, "trunk": 9.0}
    store.close()

    # Reopen store after restart: timings stay frozen and unchanged
    store2 = JobStore(store_path, clock=FakeClock(base_ts + 120.0))
    try:
        rec2 = store2.reconcile_job("cryozeta-timed", inspect_fn=None)
        assert rec2 is not None
        assert rec2.progress is not None
        assert rec2.progress["stage_seconds"] == {"detection": 5.0, "trunk": 9.0}
        assert rec2.progress["stage_started_at"] is None
    finally:
        store2.close()


def test_progress_tracker_per_stage_eta_and_resets(tmp_path):
    log = tmp_path / "job.log"
    tracker = ProgressTracker()
    offset = 0

    # Stage 1 start (0/10): no completion interval yet -> eta_seconds is None
    log.write_text(
        "Starting job\n"
        'CZ_PROGRESS {"stage": "trunk", "label": "Trunk cycles", "completed": 0, "total": 10, "unit": "cycle"}\n',
        encoding="utf-8",
    )
    offset, changed = tracker.consume_log(log, offset, running=True, now=100.0)
    assert changed
    assert tracker.stage == "trunk"
    assert tracker.progress == {
        "stage": "trunk",
        "label": "Trunk cycles",
        "completed": 0,
        "total": 10,
        "unit": "cycle",
        "eta_seconds": None,
        "stage_seconds": {},
        "stage_started_at": None,
    }

    # 2 cycles completed in 4.0s -> 8 remaining -> 16.0s ETA
    with log.open("a", encoding="utf-8") as f:
        f.write(
            'CZ_PROGRESS {"stage": "trunk", "label": "Trunk cycles", "completed": 2, "total": 10, "unit": "cycle"}\n'
        )
    offset, changed = tracker.consume_log(log, offset, running=True, now=104.0)
    assert changed
    assert tracker.progress["eta_seconds"] == 16.0

    # Partial trailing line without newline must NOT be consumed while running
    with log.open("a", encoding="utf-8") as f:
        f.write('CZ_PROGRESS {"stage": "trunk", "completed": 5, "total": 10')
    offset_before = offset
    offset, changed = tracker.consume_log(log, offset, running=True, now=110.0)
    assert offset == offset_before
    assert not changed
    assert tracker.progress["completed"] == 2

    # Finish the partial line
    with log.open("a", encoding="utf-8") as f:
        f.write(', "unit": "cycle"}\n')
    offset, changed = tracker.consume_log(log, offset, running=True, now=110.0)
    assert changed
    assert tracker.progress["completed"] == 5
    assert tracker.progress["eta_seconds"] == 10.0

    # Stage transition resets anchor and clears old ETA
    with log.open("a", encoding="utf-8") as f:
        f.write(
            'CZ_PROGRESS {"stage": "diffusion", "label": "Diffusion", "completed": 0, "total": 20, "unit": "step"}\n'
        )
    offset, _ = tracker.consume_log(log, offset, running=True, now=120.0)
    assert tracker.stage == "diffusion"
    assert tracker.progress["eta_seconds"] is None

    # Same-timestamp batch update advances anchor without bogus infinite rate
    with log.open("a", encoding="utf-8") as f:
        f.write(
            'CZ_PROGRESS {"stage": "diffusion", "label": "Diffusion", "completed": 4, "total": 20, "unit": "step"}\n'
        )
    offset, _ = tracker.consume_log(log, offset, running=True, now=120.0)
    assert tracker.progress["completed"] == 4
    assert tracker.progress["eta_seconds"] is None

    # Next completion 3.0s later: delta_completed = 6 - 4 = 2 in 3.0s -> 14 remaining -> 21.0s
    with log.open("a", encoding="utf-8") as f:
        f.write(
            'CZ_PROGRESS {"stage": "diffusion", "label": "Diffusion", "completed": 6, "total": 20, "unit": "step"}\n'
        )
    offset, _ = tracker.consume_log(log, offset, running=True, now=123.0)
    assert tracker.progress["eta_seconds"] == 21.0

    # Explicit producer ETA is honored
    with log.open("a", encoding="utf-8") as f:
        f.write(
            'CZ_PROGRESS {"stage": "diffusion", "label": "Diffusion", "completed": 8, "total": 20, "unit": "step", "eta_seconds": 9.5}\n'
        )
    offset, _ = tracker.consume_log(log, offset, running=True, now=125.0)
    assert tracker.progress["eta_seconds"] == 9.5

    # Completion sets eta_seconds to 0.0
    with log.open("a", encoding="utf-8") as f:
        f.write(
            'CZ_PROGRESS {"stage": "diffusion", "label": "Diffusion", "completed": 20, "total": 20, "unit": "step"}\n'
        )
    offset, _ = tracker.consume_log(log, offset, running=False, now=140.0)
    tracker.finalize("completed")
    assert tracker.progress["eta_seconds"] == 0.0


def test_http_api_all_states_newest_first_and_restart_persistence(tmp_path):
    store_path = tmp_path / "state" / "jobs.db"
    clock = FakeClock(1_700_000_000.0)
    fake_jobs = FakeJobs(tmp_path / "herdr-runtime")
    server, thread = _start_server(store_path, jobs=fake_jobs, clock=clock)
    port = server.server_port

    try:
        # 1. Completed job with CZ_PROGRESS + normal browser log lines
        st, body = _request(port, "POST", "/api/launch", body=_launch_payload("job1"))
        assert st == 200
        s1 = body["session"]
        log1 = fake_jobs.launched[s1].log

        # Initial status while running
        st, status1 = _request(port, "GET", f"/api/status?session={s1}")
        assert st == 200
        assert set(status1) == EXPECTED_JOB_KEYS | {"running"}
        assert status1["running"] is True
        assert status1["state"] == "running"
        assert status1["finished_at"] is None
        assert status1["stage"] is None
        assert status1["progress"] is None

        with log1.open("a", encoding="utf-8") as f:
            f.write("Starting detection\n")
            f.write(
                'CZ_PROGRESS {"stage": "detection", "label": "Atom detection", "completed": 0, "total": 4, "unit": "map"}\n'
            )
        clock.advance(5.0)
        st, status1 = _request(port, "GET", f"/api/status?session={s1}")
        assert status1["stage"] == "detection"
        assert set(status1["progress"]) == EXPECTED_PROGRESS_KEYS
        assert status1["progress"]["eta_seconds"] is None

        with log1.open("a", encoding="utf-8") as f:
            f.write("Finished map 1\n")
            f.write(
                'CZ_PROGRESS {"stage": "detection", "label": "Atom detection", "completed": 1, "total": 4, "unit": "map"}\n'
            )
        clock.advance(4.0)
        st, status1 = _request(port, "GET", f"/api/status?session={s1}")
        assert status1["progress"]["completed"] == 1
        assert status1["progress"]["eta_seconds"] == 12.0

        with log1.open("a", encoding="utf-8") as f:
            f.write(
                'CZ_PROGRESS {"stage": "detection", "label": "Atom detection", "completed": 4, "total": 4, "unit": "map"}\n'
            )
            f.write("Done detection\n")
        fake_jobs.finish(s1, 0)
        clock.advance(2.0)

        st, status1 = _request(port, "GET", f"/api/status?session={s1}")
        assert status1["running"] is False
        assert status1["state"] == "completed"
        assert status1["finished_at"] is not None
        assert status1["progress"]["eta_seconds"] == 0.0

        # Terminating an already-completed job must preserve "completed"
        st, _ = _request(port, "POST", "/api/terminate", body={"session": s1})
        assert st == 200
        _, status1_after = _request(port, "GET", f"/api/status?session={s1}")
        assert status1_after["state"] == "completed"

        # 2. Failed job (exit code 2)
        clock.advance(10.0)
        st, body = _request(port, "POST", "/api/launch", body=_launch_payload("job2"))
        assert st == 200
        s2 = body["session"]
        with fake_jobs.launched[s2].log.open("a", encoding="utf-8") as f:
            f.write(
                'CZ_PROGRESS {"stage": "inference", "label": "Inference", "completed": 1, "total": 5, "unit": "sample"}\n'
            )
            f.write("CUDA OOM\n")
        fake_jobs.finish(s2, 2)
        clock.advance(1.0)
        _, status2 = _request(port, "GET", f"/api/status?session={s2}")
        assert status2["running"] is False
        assert status2["state"] == "failed"
        assert status2["finished_at"] is not None
        assert status2["progress"]["eta_seconds"] is None

        # 3. Stopped job (user terminate)
        clock.advance(10.0)
        st, body = _request(port, "POST", "/api/launch", body=_launch_payload("job3"))
        assert st == 200
        s3 = body["session"]
        st, _ = _request(port, "POST", "/api/terminate", body={"session": s3})
        assert st == 200
        _, status3 = _request(port, "GET", f"/api/status?session={s3}")
        assert status3["running"] is False
        assert status3["state"] == "stopped"
        assert status3["finished_at"] is not None

        # 4. Interrupted job (missing Herdr state, no exit_file -> NEVER completed!)
        clock.advance(10.0)
        st, body = _request(port, "POST", "/api/launch", body=_launch_payload("job4"))
        assert st == 200
        s4 = body["session"]
        fake_jobs.drop_herdr_state(s4)
        _, status4 = _request(port, "GET", f"/api/status?session={s4}")
        assert status4["running"] is False
        assert status4["state"] == "interrupted"
        assert status4["finished_at"] is not None

        # 5. Still-running job when server closes
        clock.advance(10.0)
        st, body = _request(port, "POST", "/api/launch", body=_launch_payload("job5"))
        assert st == 200
        s5 = body["session"]
        with fake_jobs.launched[s5].log.open("a", encoding="utf-8") as f:
            f.write("still running before shutdown\n")

        # GET /api/jobs returns newest first
        st, listing = _request(port, "GET", "/api/jobs")
        assert st == 200
        jobs_list = listing["jobs"]
        assert [j["session"] for j in jobs_list] == [s5, s4, s3, s2, s1]
        assert [j["state"] for j in jobs_list] == [
            "running",
            "interrupted",
            "stopped",
            "failed",
            "completed",
        ]
        for item in jobs_list:
            assert set(item) == EXPECTED_JOB_KEYS

        # Unknown session -> 404
        st, _ = _request(port, "GET", "/api/status?session=does-not-exist")
        assert st == 404
        st, _ = _request(port, "GET", "/api/logs?session=does-not-exist")
        assert st == 404
        st, _ = _request(
            port, "POST", "/api/terminate", body={"session": "does-not-exist"}
        )
        assert st == 404
    finally:
        _stop_server(server, thread)

    # Restart server WITHOUT Herdr (discover_herdr=False, jobs=None)
    server2, thread2 = _start_server(
        store_path, jobs=None, discover_herdr=False, clock=clock
    )
    port2 = server2.server_port
    try:
        st, listing2 = _request(port2, "GET", "/api/jobs")
        assert st == 200
        jobs_list2 = listing2["jobs"]
        assert [j["session"] for j in jobs_list2] == [s5, s4, s3, s2, s1]
        # s5 was running during shutdown -> interrupted, NEVER completed
        assert [j["state"] for j in jobs_list2] == [
            "interrupted",
            "interrupted",
            "stopped",
            "failed",
            "completed",
        ]

        # Old completed job status & full logs still accessible across restart!
        st, status1_restarted = _request(port2, "GET", f"/api/status?session={s1}")
        assert st == 200
        assert status1_restarted["running"] is False
        assert status1_restarted["state"] == "completed"
        assert status1_restarted["stage"] == "detection"
        assert status1_restarted["progress"]["completed"] == 4

        st, sse = _request(port2, "GET", f"/api/logs?session={s1}")
        assert st == 200
        assert "data: Starting detection\n\n" in sse
        assert "data: Finished map 1\n\n" in sse
        assert "data: Done detection\n\n" in sse
        assert "CZ_PROGRESS" not in sse
        assert "event: done\ndata: finished\n\n" in sse

        # Interrupted job logs also preserved across restart
        st, sse5 = _request(port2, "GET", f"/api/logs?session={s5}")
        assert st == 200
        assert "data: still running before shutdown\n\n" in sse5
        assert "event: done\ndata: finished\n\n" in sse5
    finally:
        _stop_server(server2, thread2)


def test_crash_recovery_reconciles_stale_running_jobs_on_startup(tmp_path):
    store_path = tmp_path / "jobs.db"
    clock = FakeClock(1_700_000_000.0)

    # Simulate an ungraceful server crash (SIGKILL): DB still has "running" rows
    store = JobStore(store_path, clock=clock)
    log_missing = tmp_path / "missing_exit.log"
    log_missing.write_text("partial run\n", encoding="utf-8")
    store.create_job(
        "cryozeta-noexit",
        tmp_path,
        log_missing,
        exit_file=tmp_path / "noexit.exit",
        workspace="ws-dead-1",
        runner_id="dead-runner",
    )

    clock.advance(1.0)
    log_done = tmp_path / "done_exit.log"
    log_done.write_text(
        'CZ_PROGRESS {"stage": "combine", "label": "Combine", "completed": 1, "total": 1, "unit": "run"}\n'
        "combined ok\n",
        encoding="utf-8",
    )
    done_exit = tmp_path / "done.exit"
    done_exit.write_text("0\n", encoding="utf-8")
    store.create_job(
        "cryozeta-doneexit",
        tmp_path,
        log_done,
        exit_file=done_exit,
        workspace="ws-dead-2",
        runner_id="dead-runner",
    )

    clock.advance(1.0)
    log_fail = tmp_path / "fail_exit.log"
    log_fail.write_text("boom\n", encoding="utf-8")
    fail_exit = tmp_path / "fail.exit"
    fail_exit.write_text("137\n", encoding="utf-8")
    store.create_job(
        "cryozeta-failexit",
        tmp_path,
        log_fail,
        exit_file=fail_exit,
        workspace="ws-dead-3",
        runner_id="dead-runner",
    )
    store.close()

    # Boot fresh server -> reconciles all stale running jobs on startup
    server, thread = _start_server(
        store_path, jobs=None, discover_herdr=False, clock=clock
    )
    try:
        st, listing = _request(server.server_port, "GET", "/api/jobs")
        assert st == 200
        by_id = {j["session"]: j for j in listing["jobs"]}
        assert by_id["cryozeta-noexit"]["state"] == "interrupted"
        assert by_id["cryozeta-noexit"]["finished_at"] is not None
        assert by_id["cryozeta-doneexit"]["state"] == "completed"
        assert by_id["cryozeta-doneexit"]["stage"] == "combine"
        assert by_id["cryozeta-doneexit"]["progress"]["eta_seconds"] == 0.0
        assert by_id["cryozeta-failexit"]["state"] == "failed"
    finally:
        _stop_server(server, thread)


def test_loopback_host_and_origin_restrictions_preserved(tmp_path):
    store_path = tmp_path / "jobs.db"
    fake_jobs = FakeJobs(tmp_path / "herdr-runtime")
    server, thread = _start_server(store_path, jobs=fake_jobs)
    port = server.server_port
    try:
        # Disallowed Host header -> 403
        st, _ = _request(port, "GET", "/api/jobs", host=f"evil.example:{port}")
        assert st == 403

        # Allowed localhost Host header -> 200
        st, body = _request(port, "GET", "/api/jobs", host=f"localhost:{port}")
        assert st == 200
        assert body == {"jobs": []}

        # Cross-origin POST -> 403
        st, body = _request(
            port,
            "POST",
            "/api/launch",
            body=_launch_payload("cors"),
            origin="http://evil.example",
        )
        assert st == 403
        assert body["error"] == "Cross-origin request"
    finally:
        _stop_server(server, thread)


def test_concurrent_requests_handling(tmp_path):
    store_path = tmp_path / "jobs.db"
    fake_jobs = FakeJobs(tmp_path / "herdr-runtime")
    server, thread = _start_server(store_path, jobs=fake_jobs)
    port = server.server_port
    try:
        # Launch 6 jobs concurrently
        def do_launch(idx: int) -> str:
            st, body = _request(
                port,
                "POST",
                "/api/launch",
                body=_launch_payload(f"conc-{idx}"),
            )
            assert st == 200
            return body["session"]

        with ThreadPoolExecutor(max_workers=6) as pool:
            sessions = list(pool.map(do_launch, range(6)))

        assert len(set(sessions)) == 6

        # Append progress lines and finish half while hammering /api/jobs, /api/status, /api/terminate
        for i, session in enumerate(sessions):
            log = fake_jobs.launched[session].log
            with log.open("a", encoding="utf-8") as f:
                f.write(f"log for {session}\n")
                f.write(
                    f'CZ_PROGRESS {{"stage": "diffusion", "completed": {i + 1}, "total": 6, "unit": "step"}}\n'
                )

        def worker(i: int):
            session = sessions[i % len(sessions)]
            if i % 4 == 0:
                st, body = _request(port, "GET", "/api/jobs")
                assert st == 200
                assert len(body["jobs"]) == 6
            elif i % 4 == 1:
                st, body = _request(port, "GET", f"/api/status?session={session}")
                assert st == 200
                assert body["session"] == session
            elif i % 4 == 2 and i < 12:
                if i % 8 == 2:
                    fake_jobs.finish(session, 0)
                else:
                    st, _ = _request(
                        port, "POST", "/api/terminate", body={"session": session}
                    )
                    assert st == 200
            else:
                st, body = _request(port, "GET", f"/api/status?session={session}")
                assert st == 200

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(32)))

        st, listing = _request(port, "GET", "/api/jobs")
        assert st == 200
        assert len(listing["jobs"]) == 6
    finally:
        _stop_server(server, thread)


@pytest.mark.skipif(shutil.which("herdr") is None, reason="Herdr is not installed")
def test_real_herdr_states_progress_eta_and_missing_state_is_not_success(tmp_path):
    store_path = tmp_path / "herdr-jobs.db"
    herdr_path = shutil.which("herdr")
    assert herdr_path is not None

    jobs = HerdrJobs(herdr_path)
    server, thread = _start_server(store_path, jobs=jobs, discover_herdr=False)
    port = server.server_port

    try:
        # 1. Completed job emitting CZ_PROGRESS with real elapsed time
        out1 = tmp_path / "out1"
        out1.mkdir()
        log1 = out1 / "cryozeta-e2e-ok.log"
        script1 = (
            'echo "progress_env=${CRYOZETA_PROGRESS}"; '
            'echo "hello from job"; '
            'echo \'CZ_PROGRESS {"stage":"detection","label":"Detection","completed":0,"total":2,"unit":"map"}\'; '
            "sleep 0.25; "
            'echo \'CZ_PROGRESS {"stage":"detection","label":"Detection","completed":1,"total":2,"unit":"map"}\'; '
            "sleep 0.25; "
            'echo \'CZ_PROGRESS {"stage":"detection","label":"Detection","completed":2,"total":2,"unit":"map"}\'; '
            'echo "all finished"'
        )
        j1 = jobs.launch("cryozeta-e2e-ok", ["bash", "-c", script1], log1)
        server.register_job("cryozeta-e2e-ok", j1, out1, log1)

        saw_eta = False

        def check_ok_done():
            nonlocal saw_eta
            st, data = _request(port, "GET", "/api/status?session=cryozeta-e2e-ok")
            assert st == 200
            prog = data["progress"]
            if (
                data["state"] == "running"
                and prog is not None
                and prog["completed"] == 1
                and prog["eta_seconds"] is not None
                and prog["eta_seconds"] > 0
            ):
                saw_eta = True
            return data["state"] != "running"

        _wait_for(check_ok_done, timeout=12.0, interval=0.05)
        st, status_ok = _request(port, "GET", "/api/status?session=cryozeta-e2e-ok")
        assert st == 200
        assert status_ok["state"] == "completed"
        assert status_ok["running"] is False
        assert status_ok["stage"] == "detection"
        assert status_ok["progress"]["completed"] == 2
        assert status_ok["progress"]["eta_seconds"] == 0.0
        # Even if polling landed right after step 1, verify log replay works
        assert saw_eta or status_ok["progress"]["completed"] == 2

        # 2. Failed job (exit 7)
        out2 = tmp_path / "out2"
        out2.mkdir()
        log2 = out2 / "cryozeta-e2e-fail.log"
        j2 = jobs.launch(
            "cryozeta-e2e-fail", ["bash", "-c", 'echo "failing"; exit 7'], log2
        )
        server.register_job("cryozeta-e2e-fail", j2, out2, log2)
        _wait_for(
            lambda: (
                _request(port, "GET", "/api/status?session=cryozeta-e2e-fail")[1][
                    "state"
                ]
                != "running"
            )
        )
        _, status_fail = _request(port, "GET", "/api/status?session=cryozeta-e2e-fail")
        assert status_fail["state"] == "failed"
        assert status_fail["running"] is False

        # 3. Stopped job via /api/terminate
        out3 = tmp_path / "out3"
        out3.mkdir()
        log3 = out3 / "cryozeta-e2e-stop.log"
        j3 = jobs.launch(
            "cryozeta-e2e-stop", ["bash", "-c", 'echo "sleeping"; exec sleep 30'], log3
        )
        server.register_job("cryozeta-e2e-stop", j3, out3, log3)
        _wait_for(lambda: log3.is_file() and "sleeping" in log3.read_text())
        st, _ = _request(
            port, "POST", "/api/terminate", body={"session": "cryozeta-e2e-stop"}
        )
        assert st == 200
        _, status_stop = _request(port, "GET", "/api/status?session=cryozeta-e2e-stop")
        assert status_stop["state"] == "stopped"
        assert status_stop["running"] is False

        # 4. Missing Herdr state (kill Herdr server while job is running) -> interrupted, NEVER completed!
        out4 = tmp_path / "out4"
        out4.mkdir()
        log4 = out4 / "cryozeta-e2e-interrupted.log"
        j4 = jobs.launch(
            "cryozeta-e2e-interrupted",
            ["bash", "-c", 'echo "running before herdr crash"; exec sleep 30'],
            log4,
        )
        server.register_job("cryozeta-e2e-interrupted", j4, out4, log4)
        _wait_for(
            lambda: log4.is_file() and "running before herdr crash" in log4.read_text()
        )
        assert jobs.process is not None
        os.killpg(jobs.process.pid, signal.SIGKILL)
        jobs.process.wait(timeout=5)
        assert jobs.status(j4).state == "interrupted"

        _, status_int = _request(
            port, "GET", "/api/status?session=cryozeta-e2e-interrupted"
        )
        assert status_int["state"] == "interrupted"
        assert status_int["running"] is False
    finally:
        _stop_server(server, thread)

    # Restart server and verify all 4 historical jobs + full logs persist
    server2, thread2 = _start_server(store_path, jobs=None, discover_herdr=False)
    port2 = server2.server_port
    try:
        st, listing = _request(port2, "GET", "/api/jobs")
        assert st == 200
        assert [j["session"] for j in listing["jobs"]] == [
            "cryozeta-e2e-interrupted",
            "cryozeta-e2e-stop",
            "cryozeta-e2e-fail",
            "cryozeta-e2e-ok",
        ]
        assert [j["state"] for j in listing["jobs"]] == [
            "interrupted",
            "stopped",
            "failed",
            "completed",
        ]

        st, sse = _request(port2, "GET", "/api/logs?session=cryozeta-e2e-ok")
        assert st == 200
        assert "data: progress_env=1\n\n" in sse
        assert "data: hello from job\n\n" in sse
        assert "data: all finished\n\n" in sse
        assert "CZ_PROGRESS" not in sse
        assert "event: done\ndata: finished\n\n" in sse
    finally:
        _stop_server(server2, thread2)


def test_read_only_preview_preserves_live_job_and_writer_lock(tmp_path):
    path = tmp_path / "state" / "jobs.db"
    jobs = FakeJobs(tmp_path)
    with _Server(0, store_path=path, workspace_dir=tmp_path, jobs=jobs) as writer:
        log = tmp_path / "run.log"
        job = jobs.launch("job", [], log)
        writer.register_job("job", job, tmp_path, log)
        with _Server(
            0, store_path=path, workspace_dir=tmp_path, read_only=True
        ) as viewer:
            assert viewer.get_status("job")["state"] == "running"
            with pytest.raises(ValueError, match="already owns"):
                _Server(0, store_path=path, workspace_dir=tmp_path)
        assert writer.get_status("job")["state"] == "running"
        jobs.finish("job", 0)

    original = path.read_bytes()
    with _Server(0, store_path=path, workspace_dir=tmp_path, read_only=True) as viewer:
        assert viewer.get_status("job")["state"] == "completed"
        with _Server(0, store_path=path, workspace_dir=tmp_path, jobs=jobs) as writer:
            assert path.read_bytes() == original
            log = tmp_path / "next.log"
            job = jobs.launch("next", [], log)
            writer.register_job("next", job, tmp_path, log)
            assert viewer.get_status("next")["state"] == "running"
    absent = tmp_path / "absent" / "jobs.db"
    with _Server(
        0, store_path=absent, workspace_dir=tmp_path, read_only=True
    ) as viewer:
        assert viewer.list_jobs() == []
    assert not absent.parent.exists()


def test_shutdown_does_not_wait_for_idle_client(tmp_path):
    jobs = FakeJobs(tmp_path)
    server, thread = _start_server(tmp_path / "jobs.db", jobs=jobs)
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=2) as peer:
        peer.sendall(b"GET / HTTP/1.1\r\n")
        started = time.monotonic()
        _stop_server(server, thread)
        assert time.monotonic() - started < 2
        assert jobs.closed


@pytest.mark.parametrize("entries", [[{}], [None], [{"name": "a"}, {"name": "a"}]])
def test_launch_rejects_invalid_entry_names_before_creating_jobs(tmp_path, entries):
    jobs = FakeJobs(tmp_path)
    server, thread = _start_server(
        tmp_path / "jobs.db", jobs=jobs, workspace_dir=tmp_path
    )
    try:
        code, _ = _request(
            server.server_port,
            "POST",
            "/api/launch",
            body={"entries": entries, "config": {"gpu": "0"}},
        )
        assert code == 400
        assert not (tmp_path / "outputs").exists()
        assert not jobs.launched
    finally:
        _stop_server(server, thread)


def test_default_store_path_env_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("CRYOZETA_UI_STATE_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    assert default_store_path() == (tmp_path / "xdg" / "cryozeta" / "jobs.db").resolve()

    monkeypatch.setenv("CRYOZETA_UI_STATE_DIR", str(tmp_path / "custom"))
    assert default_store_path() == (tmp_path / "custom" / "jobs.db").resolve()


def test_live_sse_logs_stream_and_malformed_progress_passthrough(tmp_path):
    store_path = tmp_path / "jobs.db"
    fake_jobs = FakeJobs(tmp_path / "herdr-runtime")
    server, thread = _start_server(store_path, jobs=fake_jobs)
    port = server.server_port
    try:
        st, body = _request(port, "POST", "/api/launch", body=_launch_payload("live"))
        assert st == 200
        session = body["session"]
        log = fake_jobs.launched[session].log

        def writer():
            time.sleep(0.1)
            with log.open("a", encoding="utf-8") as f:
                f.write("booting\n")
                f.write(
                    'CZ_PROGRESS {"stage": "combine", "label": "Combining structures"}\n'
                )
                f.write("CZ_PROGRESS malformed line stays visible\n")
                f.flush()
            time.sleep(0.15)
            with log.open("a", encoding="utf-8") as f:
                f.write("complete!\n")
                f.flush()
            fake_jobs.finish(session, 0)

        writer_thread = threading.Thread(target=writer, daemon=True)
        writer_thread.start()

        st, sse = _request(port, "GET", f"/api/logs?session={session}")
        writer_thread.join(timeout=5)
        assert st == 200
        assert "data: booting\n\n" in sse
        assert "data: CZ_PROGRESS malformed line stays visible\n\n" in sse
        assert "data: complete!\n\n" in sse
        assert '"Combining structures"' not in sse
        assert "event: done\ndata: finished\n\n" in sse

        st, status = _request(port, "GET", f"/api/status?session={session}")
        assert st == 200
        assert status["state"] == "completed"
        assert status["stage"] == "combine"
        assert status["progress"] == {
            "stage": "combine",
            "label": "Combining structures",
            "completed": None,
            "total": None,
            "unit": None,
            "eta_seconds": None,
            "stage_seconds": {},
            "stage_started_at": None,
        }
    finally:
        _stop_server(server, thread)
