# Copyright (C) 2026 KiharaLab, Purdue University
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Opt-in machine-readable progress reporting for CryoZeta inference runs."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TextIO

PROGRESS_ENV_VAR = "CRYOZETA_PROGRESS"
PROGRESS_PREFIX = "CZ_PROGRESS"
VALID_STAGES = frozenset({"detection", "trunk", "diffusion", "fitting", "export"})

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_LABEL_PREFIX: ContextVar[str] = ContextVar(
    "cryozeta_progress_label_prefix", default=""
)
_UNSET = object()


def progress_enabled() -> bool:
    """Return True when opt-in CZ_PROGRESS emission is active on rank 0."""
    value = os.environ.get(PROGRESS_ENV_VAR, "")
    if value.strip().lower() not in _TRUTHY_VALUES:
        return False
    return os.environ.get("RANK", "0").strip() in {"", "0"}


@contextmanager
def progress_context(prefix: str) -> Iterator[None]:
    """Attach a temporary label prefix to emitted progress events."""
    clean = prefix.strip()
    if not clean:
        yield
        return
    current = _LABEL_PREFIX.get()
    combined = f"{current} / {clean}" if current else clean
    token = _LABEL_PREFIX.set(combined)
    try:
        yield
    finally:
        _LABEL_PREFIX.reset(token)


def _normalize_eta(eta_seconds: float | None) -> float | None:
    if eta_seconds is None:
        return None
    val = float(eta_seconds)
    if not math.isfinite(val):
        return None
    return round(max(0.0, val), 1)


def format_progress_line(
    stage: str,
    label: str,
    completed: int,
    total: int | None,
    unit: str,
    eta_seconds: float | None = None,
) -> str:
    """Format a single CZ_PROGRESS JSON line (without trailing newline)."""
    if stage not in VALID_STAGES:
        raise ValueError(
            f"Unsupported progress stage {stage!r}; expected one of {sorted(VALID_STAGES)}"
        )
    prefix = _LABEL_PREFIX.get()
    full_label = f"{prefix}: {label}" if prefix and label else (prefix or label)
    payload = {
        "stage": stage,
        "label": full_label,
        "completed": max(0, int(completed)),
        "total": None if total is None else max(0, int(total)),
        "unit": str(unit),
        "eta_seconds": _normalize_eta(eta_seconds),
        "timestamp": time.time(),
    }
    return f"{PROGRESS_PREFIX} {json.dumps(payload, separators=(',', ':'))}"


def emit_progress(
    stage: str,
    label: str,
    completed: int,
    total: int | None,
    unit: str,
    eta_seconds: float | None = None,
    *,
    stream: TextIO | None = None,
) -> bool:
    """Emit a CZ_PROGRESS JSON line if CRYOZETA_PROGRESS is enabled."""
    if not progress_enabled():
        return False
    line = format_progress_line(
        stage=stage,
        label=label,
        completed=completed,
        total=total,
        unit=unit,
        eta_seconds=eta_seconds,
    )
    out = sys.stdout if stream is None else stream
    out.write(line + "\n")
    out.flush()
    return True


class ProgressTracker:
    """Track monotonic progress and wall-clock ETA for a pipeline stage."""

    def __init__(
        self,
        stage: str,
        *,
        total: int | None = None,
        unit: str = "items",
        label: str = "",
        enabled: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
        stream: TextIO | None = None,
    ) -> None:
        if stage not in VALID_STAGES:
            raise ValueError(
                f"Unsupported progress stage {stage!r}; expected one of {sorted(VALID_STAGES)}"
            )
        self.stage = stage
        self.total: int | None = None if total is None else max(0, int(total))
        self.unit = str(unit)
        self.label = label
        self.completed = 0
        self.enabled = progress_enabled() if enabled is None else bool(enabled)
        self._clock = clock
        self._stream = stream
        self._start_time: float | None = self._clock() if self.enabled else None

    def reset_timer(self) -> None:
        """Reset the ETA baseline without emitting an event."""
        if self.enabled:
            self._start_time = self._clock()

    def _compute_eta(self, completed: int, total: int | None) -> float | None:
        if total is None:
            return None
        if total == 0 or completed >= total:
            return 0.0
        if completed <= 0 or self._start_time is None:
            return None
        elapsed = max(0.0, self._clock() - self._start_time)
        return elapsed * (total - completed) / completed

    def _write(self, label: str, eta_seconds: float | None) -> None:
        line = format_progress_line(
            stage=self.stage,
            label=label,
            completed=self.completed,
            total=self.total,
            unit=self.unit,
            eta_seconds=eta_seconds,
        )
        out = sys.stdout if self._stream is None else self._stream
        out.write(line + "\n")
        out.flush()

    def start(self, label: str | None = None, completed: int = 0) -> None:
        """Start the ETA timer and emit an initial progress event."""
        if not self.enabled:
            return
        if label is not None:
            self.label = label
        self.completed = max(0, int(completed))
        self._start_time = self._clock()
        eta = 0.0 if (self.total is not None and self.completed >= self.total) else None
        self._write(self.label, eta)

    def update(
        self,
        completed: int,
        *,
        label: str | None = None,
        total: int | object | None = _UNSET,
        unit: str | None = None,
    ) -> None:
        """Update progress count and emit a progress event with ETA."""
        if not self.enabled:
            return
        if label is not None:
            self.label = label
        if total is not _UNSET:
            self.total = None if total is None else max(0, int(total))
        if unit is not None:
            self.unit = str(unit)
        self.completed = max(0, int(completed))
        eta = self._compute_eta(self.completed, self.total)
        self._write(self.label, eta)

    def advance(self, delta: int = 1, *, label: str | None = None) -> None:
        """Advance progress by delta and emit a progress event."""
        if not self.enabled:
            return
        self.update(self.completed + int(delta), label=label)

    def finish(self, label: str | None = None) -> None:
        """Emit a terminal completion event with eta_seconds=0.0."""
        if not self.enabled:
            return
        if label is not None:
            self.label = label
        if self.total is not None:
            self.completed = self.total
        self._write(self.label, 0.0)
