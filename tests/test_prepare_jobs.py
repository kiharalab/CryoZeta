from __future__ import annotations

import json
import os
import shutil
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner

from cryozeta.runner import prepare_json, prepare_json_ui
from cryozeta.runner.prepare_jobs import HerdrJobs
from cryozeta.runner.prepare_json_ui import (
    _Handler,
    _Server,
    resolve_input_name,
    resolve_workspace_dir,
    sanitize_input_stem,
)


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, None),
        ({"support_point_ratio": 0.75}, "0.75"),
        ({"support_point_ratio": 1.25}, "1.25"),
    ],
)
def test_launch_forwards_support_point_ratio(tmp_path, settings, expected):
    jobs = Mock()
    handler = SimpleNamespace(
        server=SimpleNamespace(jobs=jobs, sessions={}, workspace_dir=tmp_path),
        _respond=Mock(),
    )
    config = {
        "gpu": "0",
        **settings,
    }
    _Handler._launch(handler, {"entries": [{"name": "example"}], "config": config})
    session, args, log = jobs.launch.call_args.args
    expected_out = (tmp_path / "outputs" / session).resolve()
    expected_json = expected_out / "example.json"
    assert args[args.index("--output-dir") + 1] == str(expected_out)
    assert args[args.index("--input-json") + 1] == str(expected_json)
    assert log == expected_out / f"{session}.log"
    assert json.loads(expected_json.read_text(encoding="utf-8")) == [
        {"name": "example"}
    ]
    if expected is None:
        assert "--support-point-ratio" not in args
    else:
        assert args[args.index("--support-point-ratio") + 1] == expected


@pytest.mark.parametrize(
    "ratio", [None, True, "0.75", 0, -1, float("inf"), float("nan")]
)
def test_launch_rejects_invalid_support_point_ratio(tmp_path, ratio):
    handler = SimpleNamespace(
        server=SimpleNamespace(jobs=Mock(), sessions={}, workspace_dir=tmp_path),
        _respond=Mock(),
    )
    config = {
        "gpu": "0",
        "support_point_ratio": ratio,
    }
    with pytest.raises(ValueError, match="support_point_ratio"):
        _Handler._launch(handler, {"entries": [{"name": "example"}], "config": config})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "payload",
    [
        {
            "entries": [{"name": "example"}],
            "config": {"gpu": "0", "output_dir": "/tmp/custom"},
        },
        {
            "entries": [{"name": "example"}],
            "config": {"gpu": "0", "json_path": "/tmp/custom.json"},
        },
        {
            "entries": [{"name": "example"}],
            "config": {"gpu": "0"},
            "output_dir": "/tmp/custom",
        },
        {
            "entries": [{"name": "example"}],
            "config": {"gpu": "0"},
            "json_path": "/tmp/custom.json",
        },
    ],
)
def test_launch_rejects_client_chosen_paths(tmp_path, payload):
    jobs = Mock()
    handler = SimpleNamespace(
        server=SimpleNamespace(jobs=jobs, sessions={}, workspace_dir=tmp_path),
        _respond=Mock(),
    )
    with pytest.raises(ValueError, match="managed by the server"):
        _Handler._launch(handler, payload)
    jobs.launch.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_input_name_sanitization_multi_entry_and_duplicate_jobs(tmp_path):
    assert sanitize_input_stem("example.json") == "example"
    assert sanitize_input_stem("/srv/assets/examples/batch (1).JSON") == "batch_1"
    assert sanitize_input_stem(r"C:\Users\alice\../../etc/passwd.json") == "passwd"
    assert sanitize_input_stem("../../") is None
    assert sanitize_input_stem("..json") is None
    assert sanitize_input_stem(".json") is None
    assert sanitize_input_stem(".hidden..file.json") == "hidden_file"
    assert sanitize_input_stem("--flag.json") == "flag"
    assert sanitize_input_stem("bad\x00name.json") is None
    bounded = sanitize_input_stem("a" * 120 + ".json")
    assert bounded is not None and len(bounded) == 64

    entries = [{"name": "first_entry"}, {"name": "second_entry"}]
    assert resolve_input_name("batch.json", entries) == "batch"
    assert resolve_input_name(None, entries) == "first_entry"
    assert resolve_input_name("../../", entries) == "first_entry"
    assert resolve_input_name(None, [{"name": "???"}, {"name": "second"}]) == "input"
    assert resolve_input_name(None, [{}]) == "input"
    with pytest.raises(ValueError, match="input_name must be a string"):
        resolve_input_name(123, entries)

    # Duplicate launches with the same input_name and suspicious input_name stay isolated inside workspace/outputs/<job_id>.
    jobs = Mock()
    handler = SimpleNamespace(
        server=SimpleNamespace(jobs=jobs, sessions={}, workspace_dir=tmp_path),
        _respond=Mock(),
    )
    _Handler._launch(
        handler,
        {
            "entries": entries,
            "config": {"gpu": "0"},
            "input_name": "../../nested/batch_targets.json",
        },
    )
    s1, args1, log1 = jobs.launch.call_args.args
    _Handler._launch(
        handler,
        {
            "entries": entries,
            "config": {"gpu": "0"},
            "input_name": "batch_targets.json",
        },
    )
    s2, args2, log2 = jobs.launch.call_args.args

    assert s1 != s2
    out1 = (tmp_path / "outputs" / s1).resolve()
    out2 = (tmp_path / "outputs" / s2).resolve()
    json1 = Path(args1[args1.index("--input-json") + 1])
    json2 = Path(args2[args2.index("--input-json") + 1])
    assert json1 == out1 / "batch_targets.json"
    assert json2 == out2 / "batch_targets.json"
    assert json1.parent == out1 and json2.parent == out2
    assert log1 == out1 / f"{s1}.log"
    assert log2 == out2 / f"{s2}.log"
    assert json.loads(json1.read_text(encoding="utf-8")) == entries
    assert json.loads(json2.read_text(encoding="utf-8")) == entries


def test_workspace_dir_cli_and_validation(tmp_path, monkeypatch):
    # Default workspace_dir uses current working directory.
    monkeypatch.chdir(tmp_path)
    assert resolve_workspace_dir(None) == tmp_path.resolve()

    # Non-existent directory is created when writable.
    created = tmp_path / "nested" / "ws"
    assert resolve_workspace_dir(created) == created.resolve()
    assert created.is_dir()

    # File path is rejected.
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        resolve_workspace_dir(not_a_dir)

    # Read-only mode tolerates a missing/read-only directory without creating it.
    missing_ro = tmp_path / "missing_ro"
    assert resolve_workspace_dir(missing_ro, read_only=True) == missing_ro.resolve()
    assert not missing_ro.exists()

    # Read-only workspace directory is rejected in normal mode (non-root).
    if os.geteuid() != 0:
        ro_dir = tmp_path / "ro_ws"
        ro_dir.mkdir()
        ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            with pytest.raises(ValueError, match="not writable"):
                resolve_workspace_dir(ro_dir, read_only=False)
            assert resolve_workspace_dir(ro_dir, read_only=True) == ro_dir.resolve()
        finally:
            ro_dir.chmod(stat.S_IRWXU)

    # CLI option parsing (including Apptainer-style override where the last --workspace-dir wins).
    captured: dict[str, object] = {}

    def fake_run_server(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(prepare_json_ui, "run_server", fake_run_server)
    cli_app = typer.Typer()
    cli_app.command()(prepare_json.ui)
    runner = CliRunner()

    ws_override = tmp_path / "override_ws"
    res = runner.invoke(
        cli_app,
        [
            "--port",
            "8510",
            "--workspace-dir",
            str(tmp_path / "first_ws"),
            "--workspace-dir",
            str(ws_override),
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["port"] == 8510
    assert captured["workspace_dir"] == ws_override.resolve()
    assert ws_override.is_dir()
    assert not (tmp_path / "first_ws").exists()

    bad = runner.invoke(cli_app, ["--workspace-dir", str(not_a_dir)])
    assert bad.exit_code != 0
    assert "not a directory" in bad.output


@pytest.mark.skipif(shutil.which("herdr") is None, reason="Herdr is not installed")
def test_real_herdr_launch_uses_workspace_paths_and_serves_results(
    tmp_path, monkeypatch
):
    import http.client

    fake_script = tmp_path / "fake_inference.sh"
    fake_script.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
input_json=""
output_dir=""
while [ $# -gt 0 ]; do
    case "$1" in
        --input-json) input_json="$2"; shift 2 ;;
        --output-dir) output_dir="$2"; shift 2 ;;
        *) shift ;;
    esac
done
echo "INPUT_JSON=$input_json"
echo "OUTPUT_DIR=$output_dir"
test -f "$input_json"
mkdir -p "$output_dir/e1/CryoZeta-Final"
printf 'data_test\\n' > "$output_dir/e1/CryoZeta-Final/e1_sample_0.cif"
""",
        encoding="utf-8",
    )
    fake_script.chmod(0o755)
    monkeypatch.setattr(prepare_json_ui, "RUN_SCRIPT", fake_script)

    workspace = tmp_path / "workspace"
    store_path = tmp_path / "state" / "jobs.db"
    herdr = HerdrJobs(shutil.which("herdr"))
    server = _Server(
        0,
        workspace_dir=workspace,
        store_path=store_path,
        jobs=herdr,
        discover_herdr=False,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port

    def req(method: str, path: str, body: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            headers = {"Host": f"127.0.0.1:{port}"}
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
                headers["Content-Length"] = str(len(payload))
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.getheader("Content-Type", "").startswith("application/json"):
                return resp.status, json.loads(raw)
            return resp.status, raw
        finally:
            conn.close()

    try:
        st, launched = req(
            "POST",
            "/api/launch",
            {
                "entries": [{"name": "e1"}, {"name": "e2"}],
                "config": {"gpu": "0", "seeds": "101"},
                "input_name": "my_run.json",
            },
        )
        assert st == 200
        session = launched["session"]
        expected_out = (workspace / "outputs" / session).resolve()
        expected_json = expected_out / "my_run.json"
        assert expected_json.is_file()

        deadline = time.monotonic() + 10.0
        status = None
        while time.monotonic() < deadline:
            st, status = req("GET", f"/api/status?session={session}")
            assert st == 200
            if status["state"] != "running":
                break
            time.sleep(0.05)

        assert status is not None
        assert status["state"] == "completed"
        assert status["output_dir"] == str(expected_out)

        st, sse = req("GET", f"/api/logs?session={session}")
        assert st == 200
        assert f"data: INPUT_JSON={expected_json}\n\n" in sse
        assert f"data: OUTPUT_DIR={expected_out}\n\n" in sse

        st, results = req("GET", f"/api/results?session={session}")
        assert st == 200
        assert [e["name"] for e in results["entries"]] == ["e1", "e2"]
        assert [s["label"] for s in results["entries"][0]["structures"]] == ["Final #1"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.skipif(shutil.which("herdr") is None, reason="Herdr is not installed")
def test_herdr_job_lifecycle(tmp_path):
    def wait_for(predicate):
        deadline = time.monotonic() + 8
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(0.05)

    jobs = HerdrJobs(shutil.which("herdr"))
    try:
        complete = jobs.launch(
            "complete", ["bash", "-c", "echo finished"], tmp_path / "complete.log"
        )
        wait_for(complete.exit_file.exists)
        assert complete.log.read_text() == "finished\n"
        assert complete.exit_file.read_text() == "0\n"
        assert not jobs.running(complete)

        running = jobs.launch(
            "running",
            ["bash", "-c", 'echo "$$"; exec sleep 30'],
            tmp_path / "long job.log",
        )
        wait_for(
            lambda: running.log.is_file() and bool(running.log.read_text().strip())
        )
        pid = int(running.log.read_text())
        assert jobs.running(running)
        jobs.terminate(running)
        assert not jobs.running(running)

        def process_exited():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            return False

        wait_for(process_exited)
    finally:
        jobs.close()
