from __future__ import annotations

import os
import shutil
import time

import pytest

from cryozeta.runner.prepare_jobs import HerdrJobs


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
