"""Which pixi environment do the launch scripts pick on each host?

Each test fakes a host with stub `uname`, `nvidia-smi` and `pixi` commands.
The `pixi` stub records the `-e` value and `CUDA_VISIBLE_DEVICES`, then
fails, so the script stops at its first pixi call.
"""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

HOSTS = {
    "gb10": ("aarch64", "12.1", "13.0"),
    "gh200": ("aarch64", "9.0", "13.0"),
    "a6000": ("x86_64", "8.6", "13.2"),
    "rtx5090": ("x86_64", "12.0", "13.0"),
    "gh200-old-driver": ("aarch64", "9.0", "12.8"),
    "arm64-no-driver": ("aarch64", "12.1", "N/A"),
    "x86-no-driver": ("x86_64", "8.6", "N/A"),
}


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


def _run(tmp_path: Path, host: str, command: list[str], env: dict | None = None):
    arch, cap, driver = HOSTS[host]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    record = tmp_path / "pixi_env"
    _stub(bin_dir / "uname", f'echo {arch}\n')
    _stub(
        bin_dir / "nvidia-smi",
        'for a; do [ "$prev" = -i ] && [ "$a" != 0 ] && { echo "No devices were found"; exit 6; }; '
        'prev=$a; done\n'
        f'case "$*" in *compute_cap*) echo {cap} ;; *--query-gpu*) echo GPU ;; '
        f'*) echo "| Driver Version: 580.95  CUDA Version: {driver} |" ;; esac\n',
    )
    _stub(
        bin_dir / "pixi",
        f'echo "$CUDA_VISIBLE_DEVICES" > "{record}.gpu"\n'
        f'while [ $# -gt 0 ]; do [ "$1" = -e ] && echo "$2" > "{record}"; shift; done\nexit 1\n',
    )
    run_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in ("PIXI_ENV", "PIXI_ENVIRONMENT_NAME", "CRYOZETA_CUDA", "CUDA_VISIBLE_DEVICES")
    }
    run_env["PATH"] = f"{bin_dir}:{run_env['PATH']}"
    run_env.update(env or {})
    result = subprocess.run(
        command, cwd=ROOT, env=run_env, capture_output=True, text=True, timeout=60
    )
    chosen = record.read_text().strip() if record.exists() else None
    gpu_record = tmp_path / "pixi_env.gpu"
    result.visible_gpus = gpu_record.read_text().strip() if gpu_record.exists() else None
    return chosen, result


DEMOS = ["inference_demo.sh", "large_inference_demo.sh"]


@pytest.mark.parametrize("demo", DEMOS)
@pytest.mark.parametrize(
    ("host", "request_", "expected"),
    [
        ("gb10", None, "cu13-arm64"),
        ("gb10", "13", "cu13-arm64"),
        ("gb10", "cu13", "cu13-arm64"),
        ("gb10", "dev-cu13", "dev-cu13-arm64"),
        ("gb10", "cu13-arm64", "cu13-arm64"),
        ("a6000", None, "default"),
        ("a6000", "13", "cu13"),
        ("a6000", "cu13", "cu13"),
        ("a6000", "cu13-arm64", "cu13"),
        ("a6000", "11", "cu11"),
        ("arm64-no-driver", None, "cu13-arm64"),
        ("x86-no-driver", None, "default"),
    ],
)
def test_demo_env(tmp_path, demo, host, request_, expected):
    args = ["bash", demo] + (["-e", request_] if request_ else [])
    chosen, result = _run(tmp_path, host, args)
    assert chosen == expected, result.stderr


@pytest.mark.parametrize("demo", DEMOS)
@pytest.mark.parametrize(
    ("host", "inherited", "expected"),
    [("gb10", "cu13", "cu13-arm64"), ("a6000", "cu11", "cu11")],
)
def test_demo_inherited_pixi_env(tmp_path, demo, host, inherited, expected):
    chosen, result = _run(
        tmp_path, host, ["bash", demo, "-g", "0"], {"PIXI_ENV": inherited}
    )
    assert chosen == expected, result.stderr


@pytest.mark.parametrize("demo", DEMOS)
@pytest.mark.parametrize("request_", ["11", "12", "default", "dev"])
def test_demo_rejects_x86_only_env_on_arm64(tmp_path, demo, request_):
    chosen, result = _run(tmp_path, "gb10", ["bash", demo, "-g", "0", "-e", request_])
    assert chosen is None
    assert result.returncode != 0
    assert "ARM64" in result.stderr


@pytest.mark.parametrize("demo", DEMOS)
def test_demo_rejects_old_driver_on_arm64(tmp_path, demo):
    chosen, result = _run(tmp_path, "gh200-old-driver", ["bash", demo, "-g", "0"])
    assert chosen is None
    assert result.returncode != 0
    assert "CUDA 13 driver" in result.stderr


@pytest.mark.parametrize(
    "script", ["scripts/run_memory_profile.sh", "scripts/run_memory_profile_nsys.sh"]
)
@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("gb10", "cu13-arm64"),
        ("gh200", "cu13-arm64"),
        ("a6000", "default"),
        ("rtx5090", "cu13"),
    ],
)
def test_memory_profile_env(tmp_path, script, host, expected):
    chosen, result = _run(tmp_path, host, ["bash", script])
    assert chosen == expected, result.stderr
    assert result.visible_gpus == "0"


@pytest.mark.parametrize(
    "script", ["scripts/run_memory_profile.sh", "scripts/run_memory_profile_nsys.sh"]
)
def test_memory_profile_keeps_cuda_visible_devices(tmp_path, script):
    _, result = _run(tmp_path, "a6000", ["bash", script], {"CUDA_VISIBLE_DEVICES": "2"})
    assert result.visible_gpus == "2", result.stderr


@pytest.mark.parametrize(
    ("host", "cryozeta_cuda", "expected"),
    [
        ("gb10", "13", "cu13-arm64"),
        ("gb10", "cu13", "cu13-arm64"),
        ("gb10", "12", "cu13-arm64"),
        ("a6000", "13", "cu13"),
        ("a6000", "bogus", "default"),
    ],
)
def test_env_setup_cryozeta_cuda(tmp_path, host, cryozeta_cuda, expected):
    _, result = _run(
        tmp_path,
        host,
        ["sh", "-c", '. ./env_setup.sh && sh -c \'echo "PIXI_ENV=$PIXI_ENV"\''],
        {"CRYOZETA_CUDA": cryozeta_cuda, "PIXI_PROJECT_ROOT": str(ROOT)},
    )
    assert f"PIXI_ENV={expected}" in result.stdout.splitlines(), result.stderr
