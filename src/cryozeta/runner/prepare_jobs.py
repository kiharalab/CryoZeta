# Copyright (C) 2026 KiharaLab, Purdue University
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run browser-launched predictions in an isolated headless Herdr server."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock


@dataclass(frozen=True)
class Job:
    workspace: str
    log: Path
    exit_file: Path


@dataclass(frozen=True)
class JobRuntimeStatus:
    state: str
    exit_code: int | None = None


def read_exit_code(exit_file: Path) -> int | None:
    try:
        text = exit_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


class HerdrJobs:
    def __init__(self, executable: str):
        self.executable = executable
        self.directory = tempfile.TemporaryDirectory(prefix="cz-herdr-")
        self.root = Path(self.directory.name)
        self.socket = self.root / "herdr.sock"
        self.process: subprocess.Popen | None = None
        self.lock = RLock()
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERDR_")
        }
        self.env.update(
            HERDR_SOCKET_PATH=str(self.socket),
            XDG_CONFIG_HOME=str(self.root),
            XDG_STATE_HOME=str(self.root),
        )
        shell = self.root / "job-shell"
        shell.write_text(
            '#!/bin/sh\nif [ -n "${CRYOZETA_JOB_SCRIPT:-}" ]; then\n'
            '    exec /usr/bin/env -u BASH_ENV /bin/bash "$CRYOZETA_JOB_SCRIPT"\n'
            "fi\nexec /bin/bash --noprofile --norc\n",
            encoding="utf-8",
        )
        shell.chmod(0o700)
        config = self.root / "herdr" / "config.toml"
        config.parent.mkdir()
        config.write_text(
            "onboarding = false\n[terminal]\n"
            f'default_shell = {json.dumps(str(shell))}\nshell_mode = "non_login"\n'
            "[update]\nversion_check = false\nmanifest_check = false\n",
            encoding="utf-8",
        )

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.executable, *args],
            env=self.env,
            check=check,
            capture_output=True,
            text=True,
            timeout=8,
        )

    def _start(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return
            log = self.root / "server.log"
            with log.open("w", encoding="utf-8") as output:
                self.process = subprocess.Popen(
                    [self.executable, "server"],
                    env=self.env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            deadline = time.monotonic() + 8
            while self.process.poll() is None and time.monotonic() < deadline:
                if (
                    self.socket.is_socket()
                    and self._run("workspace", "list", check=False).returncode == 0
                ):
                    return
                time.sleep(0.05)
            self._stop_server()
            details = log.read_text(encoding="utf-8", errors="replace").strip()
            raise OSError(
                f"Could not start the job manager: {details or 'Herdr did not become ready'}"
            )

    def launch(self, name: str, args: list[str], log: Path) -> Job:
        self._start()
        log.parent.mkdir(parents=True, exist_ok=True)
        script = self.root / f"{name}.sh"
        exit_file = log.with_suffix(".exit")
        exit_tmp = log.with_name(f".{log.stem}.exit.tmp")
        restore_env = []
        for key in ("XDG_CONFIG_HOME", "XDG_STATE_HOME"):
            if key in os.environ:
                restore_env.append(f"export {key}={shlex.quote(os.environ[key])}")
            else:
                restore_env.append(f"unset {key}")
        script.write_text(
            "\n".join(
                [
                    *restore_env,
                    'export CRYOZETA_PROGRESS="${CRYOZETA_PROGRESS:-1}"',
                    "set -o pipefail",
                    f"{shlex.join(args)} 2>&1 | tee -- {shlex.quote(str(log))}",
                    "code=$?",
                    (
                        f'printf "%s\\n" "$code" > {shlex.quote(str(exit_tmp))}'
                        f" && mv -f -- {shlex.quote(str(exit_tmp))} {shlex.quote(str(exit_file))}"
                    ),
                    'exit "$code"',
                    "",
                ]
            ),
            encoding="utf-8",
        )
        result = self._run(
            "workspace",
            "create",
            "--label",
            name,
            "--cwd",
            str(Path.cwd()),
            "--env",
            f"CRYOZETA_JOB_SCRIPT={script}",
            "--no-focus",
        )
        workspace = json.loads(result.stdout)["result"]["workspace"]["workspace_id"]
        return Job(workspace, log, exit_file)

    def _workspace_active(self, workspace: str) -> bool:
        with self.lock:
            proc = self.process
            if proc is None or proc.poll() is not None:
                return False
        if not self.socket.is_socket():
            return False
        try:
            result = self._run("workspace", "get", workspace, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def status(self, job: Job) -> JobRuntimeStatus:
        code = read_exit_code(job.exit_file)
        if code is not None:
            return JobRuntimeStatus("completed" if code == 0 else "failed", code)
        if self._workspace_active(job.workspace):
            return JobRuntimeStatus("running")
        code = read_exit_code(job.exit_file)
        if code is not None:
            return JobRuntimeStatus("completed" if code == 0 else "failed", code)
        return JobRuntimeStatus("interrupted")

    def running(self, job: Job) -> bool:
        return self.status(job).state == "running"

    def terminate(self, job: Job):
        if self.running(job):
            result = self._run("workspace", "close", job.workspace, check=False)
            if result.returncode != 0 and self.running(job):
                raise subprocess.CalledProcessError(
                    result.returncode, result.args, result.stdout, result.stderr
                )

    def _stop_server(self):
        with self.lock:
            proc = self.process
            if proc is None or proc.poll() is not None:
                return
            try:
                self._run("server", "stop", check=False)
                proc.wait(timeout=4)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()

    def close(self):
        try:
            self._stop_server()
        finally:
            self.directory.cleanup()
