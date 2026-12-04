# Copyright (C) 2026 KiharaLab, Purdue University
# SPDX-License-Identifier: GPL-3.0-or-later

"""Serve the JSON preparation UI and its local prediction jobs."""

from __future__ import annotations

import base64
import fcntl
import hmac
import http.server
import json
import os
import re
import shutil
import signal
import socket
import subprocess
from collections.abc import Callable
from contextlib import ExitStack, suppress
from pathlib import Path
from sys import float_info
from threading import Event, Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from cryozeta.runner.prepare_job_store import (
    JobRecord,
    JobStore,
    default_store_path,
    parse_progress_line,
)
from cryozeta.runner.prepare_jobs import (
    HerdrJobs,
    Job,
    JobRuntimeStatus,
    read_exit_code,
)
from cryozeta.runner.prepare_results import (
    ARTIFACT_PATH_RE,
    MAP_FILE_PATH_RE,
    build_job_results,
    extract_input_entries,
    handle_map_upload,
    list_server_maps,
    max_map_upload_bytes,
    read_server_input,
    resolve_server_map,
    serve_preview_map,
    serve_result_artifact,
)
from cryozeta.utils.paths import validate_entry_names

UI_DIR = Path(__file__).resolve().parent / "ui" / "dist"
PROJECT_ROOT = Path(os.environ.get("PIXI_PROJECT_ROOT", UI_DIR.parents[4]))
RUN_SCRIPT = PROJECT_ROOT / "inference_demo.sh"
MAX_INPUT_NAME_LENGTH = 64
_SAFE_INPUT_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _ensure_writable_dir(path: Path, *, label: str) -> None:
    readonly_fs = False
    if hasattr(os, "statvfs") and hasattr(os, "ST_RDONLY"):
        try:
            readonly_fs = bool(os.statvfs(path).f_flag & os.ST_RDONLY)
        except OSError:
            pass
    if readonly_fs or not os.access(path, os.W_OK | os.X_OK):
        raise ValueError(
            f"{label} is not writable: {path}. "
            "Pass --workspace-dir with a writable path."
        )


def resolve_workspace_dir(
    workspace_dir: Path | str | None, *, read_only: bool = False
) -> Path:
    """Resolve and validate the workspace directory used for job outputs."""
    path = (
        Path.cwd().resolve()
        if workspace_dir is None
        else Path(workspace_dir).expanduser().resolve()
    )
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"Workspace path is not a directory: {path}")
    elif not read_only:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError(
                f"Workspace directory is not writable: {path} ({exc}). "
                "Pass --workspace-dir with a writable path."
            ) from exc
    if not read_only:
        _ensure_writable_dir(path, label="Workspace directory")
        outputs_dir = path / "outputs"
        if outputs_dir.exists():
            if not outputs_dir.is_dir():
                raise ValueError(
                    f"Workspace outputs path is not a directory: {outputs_dir}"
                )
            _ensure_writable_dir(outputs_dir, label="Workspace outputs directory")
    return path


def sanitize_input_stem(raw: object) -> str | None:
    """Extract and sanitize a safe, bounded filename stem (without .json)."""
    if not isinstance(raw, str) or "\x00" in raw:
        return None
    cleaned = "".join(ch for ch in raw if ord(ch) >= 32 and ch != "\x7f").strip()
    if not cleaned or cleaned.endswith(("/", "\\")):
        return None
    basename = re.split(r"[/\\]", cleaned)[-1].strip()
    if not basename or basename in {".", ".."}:
        return None
    if basename.lower().endswith(".json"):
        basename = basename[:-5]
    safe = _SAFE_INPUT_STEM_RE.sub("_", basename)
    safe = re.sub(r"\.{2,}", "_", safe)
    safe = re.sub(r"_+", "_", safe)
    safe = safe.strip("._-")
    if len(safe) > MAX_INPUT_NAME_LENGTH:
        safe = safe[:MAX_INPUT_NAME_LENGTH].rstrip("._-")
    return safe or None


def resolve_input_name(raw_input_name: object, entries: list) -> str:
    """Resolve a safe input JSON stem from optional input_name, first entry, or 'input'."""
    if raw_input_name is not None and not isinstance(raw_input_name, str):
        raise ValueError("input_name must be a string")
    stem = sanitize_input_stem(raw_input_name)
    if stem is not None:
        return stem
    for entry in entries:
        if isinstance(entry, dict):
            entry_stem = sanitize_input_stem(entry.get("name"))
            if entry_stem is not None:
                return entry_stem
            break
    return "input"


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        port: int,
        *,
        host: str = "127.0.0.1",
        password: str | None = None,
        read_only: bool = False,
        workspace_dir: Path | str | None = None,
        store_path: Path | None = None,
        jobs: HerdrJobs | None = None,
        discover_herdr: bool = True,
        clock: Callable[[], float] | None = None,
    ):
        from ipaddress import IPv4Address

        address = IPv4Address(host)
        if address.is_unspecified or address.is_multicast:
            raise ValueError("Bind the UI to a specific interface address")
        self.read_only = read_only
        self.workspace_dir = resolve_workspace_dir(workspace_dir, read_only=read_only)
        self.host = str(address)
        self.authorization = (
            b"Basic " + base64.b64encode(f"cryozeta:{password}".encode())
            if password
            else None
        )
        self.runner_id = uuid4().hex
        self.jobs: HerdrJobs | None = jobs
        self.sessions: dict[str, Job] = {}
        self._sessions_lock = Lock()
        self._launch_lock = Lock()
        self._clients_lock = Lock()
        self._clients: set[socket.socket] = set()
        self._closed = Event()
        with ExitStack() as resources:
            db_path = Path(store_path or default_store_path()).resolve()
            if not read_only:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                lock = resources.enter_context(
                    db_path.with_name(db_path.name + ".lock").open("a")
                )
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError(
                        f"A writable Web UI already owns {db_path}"
                    ) from exc
            self.store = JobStore(db_path, clock=clock, read_only=read_only)
            resources.callback(self.store.close)
            super().__init__((self.host, port), _Handler)
            resources.callback(super().server_close)
            try:
                if self.jobs is None and discover_herdr and not read_only:
                    if executable := shutil.which("herdr"):
                        self.jobs = HerdrJobs(executable)
                self.reconcile_all()
            except Exception:
                if self.jobs is not None:
                    self.jobs.close()
                raise
            self._resources = resources.pop_all()

    def _inspect_record(self, record: JobRecord) -> JobRuntimeStatus | None:
        with self._sessions_lock:
            job = self.sessions.get(record.session)
        if job is None or self.jobs is None:
            return None
        if hasattr(self.jobs, "status"):
            return self.jobs.status(job)
        code = read_exit_code(job.exit_file)
        if code is not None:
            return JobRuntimeStatus("completed" if code == 0 else "failed", code)
        if self.jobs.running(job):
            return JobRuntimeStatus("running")
        code = read_exit_code(job.exit_file)
        if code is not None:
            return JobRuntimeStatus("completed" if code == 0 else "failed", code)
        return JobRuntimeStatus("interrupted")

    def register_job(
        self,
        session: str,
        job: Job,
        output_dir: Path,
        log: Path,
        *,
        input_entries: list[dict] | None = None,
    ) -> JobRecord:
        with self._sessions_lock:
            self.sessions[session] = job
        return self.store.create_job(
            session=session,
            output_dir=output_dir,
            log_path=log,
            exit_file=job.exit_file,
            workspace=job.workspace,
            runner_id=self.runner_id,
            input_entries=input_entries,
        )

    def launch_job(
        self, session: str, args: list[str], log: Path, input_entries: list[dict]
    ):
        with self._launch_lock:
            if self._closed.is_set() or self.jobs is None:
                raise OSError("The Web UI is shutting down")
            job = self.jobs.launch(session, args, log)
            try:
                self.register_job(
                    session, job, log.parent, log, input_entries=input_entries
                )
            except Exception:
                self.jobs.terminate(job)
                raise

    def uploads_dir(self) -> Path:
        root = self.workspace_dir / "uploads"
        if root.resolve() != root:
            raise ValueError(
                "The workspace uploads directory cannot be a symbolic link"
            )
        return root

    def upload(self, handler: _Handler) -> None:
        root = self.uploads_dir()
        root.mkdir(exist_ok=True)
        with (root / ".upload.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handler.close_connection = True
                handler._respond(429, error="Another map upload is in progress")
                return
            quota = int(os.environ.get("CRYOZETA_UI_UPLOAD_QUOTA_BYTES", 16 * 1024**3))
            used = sum(path.stat().st_size for path in root.iterdir() if path.is_file())
            available = quota - used
            if available <= 0:
                handler.close_connection = True
                handler._respond(413, error="Workspace upload quota exhausted")
                return
            handle_map_upload(
                handler, root, max_bytes=min(max_map_upload_bytes(), available)
            )

    def get_results(self, session: str) -> dict | None:
        record = self.get_job(session)
        if record is None:
            return None
        payload, manifest = build_job_results(record)
        self.store.save_result_manifest(session, manifest)
        return payload

    def get_result_manifest(self, session: str) -> dict | None:
        return self.store.get_result_manifest(session)

    def list_server_maps(self, raw_path: str | None) -> tuple[int, dict]:
        return list_server_maps(raw_path, self.uploads_dir())

    def resolve_server_map(self, raw_path) -> tuple[int, dict]:
        status, body, issued = resolve_server_map(raw_path, self.uploads_dir())
        if issued is not None:
            map_id, entry = issued
            self.store.register_preview_map(map_id, entry)
        return status, body

    def get_preview_map(self, map_id: str) -> dict | None:
        return self.store.get_preview_map(map_id)

    def reconcile_all(self) -> list[JobRecord]:
        if self._closed.is_set():
            return []
        return self.store.reconcile_all(
            inspect_fn=self._inspect_record,
            runner_id=self.runner_id,
        )

    def list_jobs(self) -> list[dict]:
        return [record.to_api_dict() for record in self.reconcile_all()]

    def get_job(self, session: str) -> JobRecord | None:
        if not session or self._closed.is_set():
            return None
        return self.store.reconcile_job(
            session,
            inspect_fn=self._inspect_record,
            runner_id=self.runner_id,
        )

    def get_status(self, session: str) -> dict | None:
        record = self.get_job(session)
        return record.to_status_dict() if record is not None else None

    def is_running(self, session: str) -> bool:
        record = self.get_job(session)
        return record is not None and record.state == "running"

    def terminate_job(self, session: str) -> bool:
        record = self.get_job(session)
        if record is None:
            return False
        if record.state != "running":
            return True
        self.store.mark_stop_requested(session)
        with self._sessions_lock:
            job = self.sessions.get(session)
        if job is not None and self.jobs is not None:
            try:
                self.jobs.terminate(job)
            except Exception:
                runtime = self._inspect_record(record)
                if runtime is not None and runtime.state == "running":
                    self.store.clear_stop_requested(session)
                raise
        self.store.reconcile_job(
            session,
            inspect_fn=self._inspect_record,
            runner_id=self.runner_id,
        )
        return True

    def process_request(self, request, client_address):
        with self._clients_lock:
            if not self._closed.is_set():
                self._clients.add(request)
                super().process_request(request, client_address)
                return
        self.shutdown_request(request)

    def shutdown_request(self, request):
        try:
            super().shutdown_request(request)
        finally:
            with self._clients_lock:
                self._clients.discard(request)

    def server_close(self):
        with self._launch_lock:
            if self._closed.is_set():
                return
            self._closed.set()
            with self._clients_lock:
                for client in self._clients:
                    with suppress(OSError):
                        client.shutdown(socket.SHUT_RDWR)
            try:
                if self.jobs is not None:
                    self.jobs.close()
            finally:
                try:
                    if not self.read_only:
                        self.store.reconcile_all(runner_id=self.runner_id)
                finally:
                    self._resources.close()


class _Handler(http.server.SimpleHTTPRequestHandler):
    server: _Server
    timeout = 30

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def handle(self):
        with suppress(BrokenPipeError, ConnectionResetError, TimeoutError):
            super().handle()

    def parse_request(self):
        if not super().parse_request():
            return False
        hosts = {self.server.host}
        if self.server.host == "127.0.0.1":
            hosts.add("localhost")
        allowed = {f"{host}:{self.server.server_port}" for host in hosts}
        if self.headers.get("Host") not in allowed:
            self.send_error(403)
            return False
        authorization = self.server.authorization
        if authorization is not None and not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), authorization
        ):
            self.send_response(401)
            self.send_header(
                "WWW-Authenticate", 'Basic realm="CryoZeta", charset="UTF-8"'
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        return True

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/api/ui-config":
            self._respond(200, read_only=self.server.read_only)
            return
        if url.path == "/api/jobs":
            self._respond(200, jobs=self.server.list_jobs())
            return
        if url.path in {
            "/api/maps",
            "/api/inputs",
            "/api/maps/resolve",
            "/api/inputs/read",
        }:
            raw_path = parse_qs(url.query).get("path", [""])[0]
            if url.path == "/api/maps":
                status, body = self.server.list_server_maps(raw_path)
            elif url.path == "/api/inputs":
                status, body = list_server_maps(
                    raw_path, self.server.uploads_dir(), json_files=True
                )
            elif url.path == "/api/inputs/read":
                status, body = read_server_input(raw_path, self.server.uploads_dir())
            else:
                status, body = self.server.resolve_server_map(raw_path)
            self._respond(status, **body)
            return
        if map_match := MAP_FILE_PATH_RE.match(url.path):
            map_id = map_match.group(1)
            serve_preview_map(
                self,
                self.server.uploads_dir(),
                self.server.get_preview_map(map_id),
                map_id,
            )
            return
        if artifact_match := ARTIFACT_PATH_RE.match(url.path):
            session = parse_qs(url.query).get("session", [""])[0]
            record = self.server.get_job(session)
            if record is None:
                self._respond(404, error="Unknown session")
                return
            manifest = self.server.get_result_manifest(session)
            serve_result_artifact(
                self,
                record,
                manifest,
                artifact_match.group(1),
                artifact_match.group(2),
            )
            return
        if url.path == "/api/results":
            session = parse_qs(url.query).get("session", [""])[0]
            results = self.server.get_results(session)
            if results is None:
                self._respond(404, error="Unknown session")
            else:
                self._respond(200, **results)
            return
        if url.path not in {"/api/logs", "/api/status"}:
            if url.path.startswith("/api/"):
                self._respond(404, error="Not found")
                return
            return super().do_GET()
        session = parse_qs(url.query).get("session", [""])[0]
        if url.path == "/api/status":
            status = self.server.get_status(session)
            if status is None:
                self._respond(404, error="Unknown session")
            else:
                self._respond(200, **status)
            return
        record = self.server.get_job(session)
        if record is None:
            self._respond(404, error="Unknown session")
        else:
            self._stream_logs(session, Path(record.log_path))

    def do_POST(self):
        if self.server.read_only:
            self._respond(403, error="This UI is running in read-only preview mode")
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers['Host']}":
            self._respond(403, error="Cross-origin request")
            return
        url = urlsplit(self.path)
        try:
            if url.path == "/api/uploads/map":
                self.server.upload(self)
                return
            payload = self._read_json()
            if url.path == "/api/launch":
                self._launch(payload)
            elif url.path == "/api/terminate":
                self._terminate(payload.get("session"))
            elif url.path == "/api/maps/resolve":
                status, body = self.server.resolve_server_map(payload.get("path"))
                self._respond(status, **body)
            else:
                self._respond(404, error="Not found")
        except ValueError as e:
            self._respond(400, error=str(e))
        except subprocess.CalledProcessError as e:
            self._respond(500, error=e.stderr.strip() or str(e))
        except (OSError, subprocess.TimeoutExpired) as e:
            self._respond(500, error=str(e))

    def _read_json(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Expected application/json")
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 16 * 1024 * 1024:
            raise ValueError("Invalid request size")
        payload = json.loads(self.rfile.read(size))
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        return payload

    def _respond(self, status: int, **data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _launch(self, payload: dict):
        entries = payload.get("entries")
        config = payload.get("config")
        if not isinstance(entries, list) or not entries or not isinstance(config, dict):
            raise ValueError("Entries and launch configuration are required")
        if (
            "json_path" in config
            or "output_dir" in config
            or "json_path" in payload
            or "output_dir" in payload
        ):
            raise ValueError(
                "Input JSON and output paths are managed by the server; remove json_path and output_dir"
            )
        validate_entry_names(entries)
        input_name = resolve_input_name(payload.get("input_name"), entries)
        gpu = config.get("gpu", "")
        seed = str(config.get("seeds") or "101")
        if not isinstance(gpu, str) or not re.fullmatch(r"[0-9]+(,[0-9]+)*", gpu):
            raise ValueError("Enter comma-separated GPU indices")
        if not re.fullmatch(r"[0-9]+", seed):
            raise ValueError("Enter a single integer seed")
        ratio = config.get("support_point_ratio")
        if "support_point_ratio" in config and (
            type(ratio) not in (int, float) or not 0 < ratio <= float_info.max
        ):
            raise ValueError("support_point_ratio must be finite and greater than zero")
        if not RUN_SCRIPT.is_file():
            raise FileNotFoundError(f"Inference launcher not found: {RUN_SCRIPT}")
        jobs = self.server.jobs
        if jobs is None:
            raise FileNotFoundError(
                "Install Herdr to start predictions from a native checkout"
            )

        mode = "cryozeta-interpolate" if config.get("interpolation") else "cryozeta"
        extra_args: list[str] = []
        if env := os.environ.get("PIXI_ENVIRONMENT_NAME"):
            extra_args.extend(["--env", env])
        for field in ("n_sample", "n_step", "n_cycle", "num_select"):
            if field in config:
                value = config[field]
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{field} must be a positive integer")
                extra_args.extend(["--" + field.replace("_", "-"), str(value)])
        if ratio is not None:
            extra_args.extend(["--support-point-ratio", str(ratio)])
        for field in ("skip_detection", "skip_inference"):
            if config.get(field):
                extra_args.append("--" + field.replace("_", "-"))
        if not config.get("skip_combine"):
            extra_args.append("--combine")
        extra_args.append("--export-support-points")
        extra_args.append("--save-map-predictions")

        workspace_dir = Path(self.server.workspace_dir).resolve()
        outputs_root = workspace_dir / "outputs"
        if outputs_root.resolve() != outputs_root:
            raise ValueError(
                "The workspace outputs directory cannot be a symbolic link"
            )
        outputs_root.mkdir(parents=True, exist_ok=True)
        for _ in range(16):
            session = f"cryozeta-{uuid4().hex[:12]}"
            output_dir = (outputs_root / session).resolve()
            if output_dir.parent != outputs_root:
                raise ValueError("Invalid job output directory")
            try:
                output_dir.mkdir(exist_ok=False)
                break
            except FileExistsError:
                continue
        else:
            raise OSError("Could not allocate a unique job output directory")

        json_path = (output_dir / f"{input_name}.json").resolve()
        if json_path.parent != output_dir:
            raise ValueError("Invalid input JSON path")

        args = [
            "bash",
            str(RUN_SCRIPT),
            "--mode",
            mode,
            "--gpu",
            gpu,
            "--seeds",
            seed,
            "--input-json",
            str(json_path),
            "--output-dir",
            str(output_dir),
            *extra_args,
        ]

        json_path.write_text(json.dumps(entries, indent=4) + "\n", encoding="utf-8")
        log = output_dir / f"{session}.log"
        if hasattr(self.server, "launch_job"):
            self.server.launch_job(
                session, args, log, extract_input_entries(entries, json_path)
            )
        else:
            self.server.sessions[session] = jobs.launch(session, args, log)
        self._respond(200, session=session, message="Prediction started")

    def _terminate(self, session):
        if not isinstance(session, str) or not session:
            self._respond(404, error="Unknown session")
            return
        if not self.server.terminate_job(session):
            self._respond(404, error="Unknown session")
            return
        self._respond(200, message="Prediction stopped")

    def _stream_logs(self, session: str, path: Path):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        offset = 0
        try:
            while True:
                running = self.server.is_running(session)
                if path.is_file():
                    with path.open("rb") as log:
                        log.seek(offset)
                        while line := log.readline():
                            if running and not line.endswith(b"\n"):
                                break
                            offset = log.tell()
                            for part in line.decode(errors="replace").splitlines():
                                if parse_progress_line(part) is not None:
                                    continue
                                self.wfile.write(f"data: {part}\n\n".encode())
                    self.wfile.flush()
                if not running:
                    self.wfile.write(b"event: done\ndata: finished\n\n")
                    self.wfile.flush()
                    return
                self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()
                if self.server._closed.wait(timeout=1.0):
                    return
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass


def _on_terminate(_signum, _frame):
    raise KeyboardInterrupt


def run_server(
    port: int = 8501,
    *,
    host: str = "127.0.0.1",
    password: str | None = None,
    read_only: bool = False,
    workspace_dir: Path | str | None = None,
):
    if not (UI_DIR / "index.html").is_file():
        raise FileNotFoundError(
            "Bundled preparation UI is missing from this installation."
        )
    previous = signal.signal(signal.SIGTERM, _on_terminate)
    try:
        with _Server(
            port,
            host=host,
            password=password,
            read_only=read_only,
            workspace_dir=workspace_dir,
        ) as server:
            print(
                f"Serving CryoZeta UI at http://{server.host}:{server.server_port} "
                f"(workspace: {server.workspace_dir})",
                flush=True,
            )
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    run_server()
