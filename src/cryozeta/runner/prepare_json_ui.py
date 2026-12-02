# Copyright (C) 2026 KiharaLab, Purdue University
# SPDX-License-Identifier: GPL-3.0-or-later

"""Serve the JSON preparation UI and its local tmux jobs."""

from __future__ import annotations

import http.server
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

UI_DIR = Path(__file__).resolve().parent / "ui" / "dist"
PROJECT_ROOT = Path(os.environ.get("PIXI_PROJECT_ROOT", UI_DIR.parents[4]))
RUN_SCRIPT = PROJECT_ROOT / "inference_demo.sh"


class _Server(http.server.ThreadingHTTPServer):
    def __init__(self, port: int):
        super().__init__(("127.0.0.1", port), _Handler)
        self.sessions: dict[str, Path] = {}
        self.tmux = ["tmux", "-L", f"cryozeta-ui-{uuid4().hex[:12]}"]
        self.tmux_env = os.environ.copy()
        prefix = self.tmux_env.get("CONDA_PREFIX")
        tmux_path = shutil.which("tmux")
        if prefix and tmux_path and not Path(tmux_path).is_relative_to(prefix):
            # A system tmux needs its own ncurses ABI. Keep the host GPU libraries.
            library_paths = self.tmux_env.pop("LD_LIBRARY_PATH", "").split(":")
            system_paths = [
                path for path in library_paths if path and path != f"{prefix}/lib"
            ]
            if system_paths:
                self.tmux_env["LD_LIBRARY_PATH"] = ":".join(system_paths)

    def run_tmux(
        self, *args: str, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*self.tmux, *args],
            check=check,
            capture_output=True,
            text=True,
            env=self.tmux_env,
        )

    def is_running(self, session: str) -> bool:
        return (
            self.run_tmux("has-session", "-t", f"={session}", check=False).returncode
            == 0
        )


class _Handler(http.server.SimpleHTTPRequestHandler):
    server: _Server

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def parse_request(self):
        if not super().parse_request():
            return False
        allowed = {
            f"{host}:{self.server.server_port}" for host in ("localhost", "127.0.0.1")
        }
        if self.headers.get("Host") not in allowed:
            self.send_error(403)
            return False
        return True

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path not in {"/api/logs", "/api/status"}:
            return super().do_GET()
        session = parse_qs(url.query).get("session", [""])[0]
        if session not in self.server.sessions:
            self._respond(404, error="Unknown session")
        elif url.path == "/api/status":
            self._respond(200, running=self.server.is_running(session))
        else:
            self._stream_logs(session, self.server.sessions[session])

    def do_POST(self):
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers['Host']}":
            self._respond(403, error="Cross-origin request")
            return
        try:
            payload = self._read_json()
            if self.path == "/api/launch":
                self._launch(payload)
            elif self.path == "/api/terminate":
                self._terminate(payload.get("session"))
            else:
                self._respond(404, error="Not found")
        except ValueError as e:
            self._respond(400, error=str(e))
        except subprocess.CalledProcessError as e:
            self._respond(500, error=e.stderr.strip() or str(e))
        except OSError as e:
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
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _launch(self, payload: dict):
        entries = payload.get("entries")
        config = payload.get("config")
        if not isinstance(entries, list) or not entries or not isinstance(config, dict):
            raise ValueError("Entries and launch configuration are required")
        json_path = _required_path(config, "json_path")
        output_dir = _required_path(config, "output_dir")
        gpu = config.get("gpu", "")
        seed = str(config.get("seeds") or "101")
        if not isinstance(gpu, str) or not re.fullmatch(r"[0-9]+(,[0-9]+)*", gpu):
            raise ValueError("Enter comma-separated GPU indices")
        if not re.fullmatch(r"[0-9]+", seed):
            raise ValueError("Enter a single integer seed")
        if not RUN_SCRIPT.is_file():
            raise FileNotFoundError(f"Inference launcher not found: {RUN_SCRIPT}")
        if not shutil.which("tmux"):
            raise FileNotFoundError("Install tmux to launch jobs from the browser")

        mode = "cryozeta-interpolate" if config.get("interpolation") else "cryozeta"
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
        ]
        if env := os.environ.get("PIXI_ENVIRONMENT_NAME"):
            args.extend(["--env", env])
        for field in ("n_sample", "n_step", "n_cycle", "num_select"):
            if field in config:
                value = config[field]
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{field} must be a positive integer")
                args.extend(["--" + field.replace("_", "-"), str(value)])
        for field in ("skip_detection", "skip_inference"):
            if config.get(field):
                args.append("--" + field.replace("_", "-"))
        if not config.get("skip_combine"):
            args.append("--combine")

        output_dir.mkdir(parents=True, exist_ok=True)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(entries, indent=4) + "\n", encoding="utf-8")
        session = f"cryozeta-{uuid4().hex[:12]}"
        log = output_dir / f"{session}.log"
        command = f"{shlex.join(args)} 2>&1 | tee -- {shlex.quote(str(log))}"
        self.server.run_tmux(
            "new-session", "-d", "-s", session, "bash", "-o", "pipefail", "-c", command
        )
        self.server.sessions[session] = log
        attach = shlex.join([*self.server.tmux, "attach", "-t", session])
        self._respond(200, session=session, message=f"Attach with: {attach}")

    def _terminate(self, session):
        if not isinstance(session, str) or session not in self.server.sessions:
            self._respond(404, error="Unknown session")
            return
        if self.server.is_running(session):
            self.server.run_tmux("kill-session", "-t", f"={session}")
        self._respond(200, message=f"Session {session} stopped")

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
                                self.wfile.write(f"data: {part}\n\n".encode())
                if not running:
                    self.wfile.write(b"event: done\ndata: finished\n\n")
                    return
                self.wfile.write(b": heartbeat\n\n")
                time.sleep(1)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _required_path(config: dict, field: str) -> Path:
    value = config.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is required")
    return Path(value.strip()).expanduser().resolve()


def run_server(port: int = 8501):
    if not (UI_DIR / "index.html").is_file():
        raise FileNotFoundError(
            "UI build missing. Run `pixi run build-prepare-ui` from the checkout."
        )
    with _Server(port) as server:
        print(
            f"Serving CryoZeta UI at http://127.0.0.1:{server.server_port}", flush=True
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    run_server()
