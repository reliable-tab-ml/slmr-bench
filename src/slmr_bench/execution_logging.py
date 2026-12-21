"""Capture one complete diagnostic log for each validate-track invocation."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO
import hashlib
import os
import sys
import threading
import time


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def execution_log_path(track_root: Path, track: str) -> Path:
    log_root = track_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = log_root / f"validate-track-{track}-{timestamp}-pid{os.getpid()}.log"
    if not base.exists():
        return base
    for suffix in range(1, 10_000):
        candidate = base.with_name(f"{base.stem}-{suffix:04d}{base.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("Unable to allocate a unique validate-track log path")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _TeeTextIO:
    def __init__(
        self,
        original: TextIO,
        log_handle: TextIO,
        lock: threading.RLock,
    ) -> None:
        self.original = original
        self.log_handle = log_handle
        self.lock = lock

    def write(self, value: str) -> int:
        with self.lock:
            written = self.original.write(value)
            self.log_handle.write(value)
            self.log_handle.flush()
            return written

    def flush(self) -> None:
        with self.lock:
            self.original.flush()
            self.log_handle.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.original, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self.original.fileno()

    @property
    def encoding(self) -> str:
        return str(getattr(self.original, "encoding", "utf-8") or "utf-8")


class ExecutionLogCapture:
    """Mirror stdout/stderr and append structured stage logs to one file."""

    def __init__(
        self,
        path: Path,
        *,
        track: str,
        command: str,
        package_root: Path,
        track_root: Path,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        self.path = path
        self.track = track
        self.command = command
        self.package_root = package_root
        self.track_root = track_root
        self.stdout = stdout or sys.stdout
        self.stderr = stderr or sys.stderr
        self.started_utc = utc_now()
        self.started_monotonic = time.monotonic()
        self._handle: TextIO | None = None
        self._stdout_redirect: Any = None
        self._stderr_redirect: Any = None
        self._lock = threading.RLock()

    def __enter__(self) -> "ExecutionLogCapture":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open(
            "x",
            encoding="utf-8",
            buffering=1,
            newline="\n",
        )
        tee_stdout = _TeeTextIO(self.stdout, self._handle, self._lock)
        tee_stderr = _TeeTextIO(self.stderr, self._handle, self._lock)
        self._stdout_redirect = redirect_stdout(tee_stdout)
        self._stderr_redirect = redirect_stderr(tee_stderr)
        self._stdout_redirect.__enter__()
        self._stderr_redirect.__enter__()
        print("=== SLMR-BENCH VALIDATE-TRACK EXECUTION LOG ===")
        print(f"Started UTC      : {self.started_utc}")
        print(f"Track            : {self.track}")
        print(f"Command          : {self.command}")
        print(f"Package root     : {self.package_root}")
        print(f"Track root       : {self.track_root}")
        print(f"Execution log    : {self.path}")
        print()
        return self

    def append_stage_logs(self, execution_root: Path) -> None:
        if self._handle is None:
            raise RuntimeError("Execution log is not open")
        stage_log_root = execution_root / "setup" / "run" / "logs"
        stage_logs = (
            sorted(stage_log_root.glob("*.log"))
            if stage_log_root.is_dir()
            else []
        )
        with self._lock:
            self._handle.write("\n=== STRUCTURED STAGE LOGS ===\n")
            if not stage_logs:
                self._handle.write("No structured stage logs were produced.\n")
            for stage_log in stage_logs:
                relative = stage_log.relative_to(execution_root)
                self._handle.write(f"\n--- {relative.as_posix()} ---\n")
                with stage_log.open(
                    "r",
                    encoding="utf-8",
                    errors="replace",
                ) as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), ""):
                        self._handle.write(chunk)
                if stage_log.stat().st_size and not self._ends_with_newline(
                    stage_log
                ):
                    self._handle.write("\n")
            self._handle.flush()

    @staticmethod
    def _ends_with_newline(path: Path) -> bool:
        with path.open("rb") as handle:
            handle.seek(-1, 2)
            return handle.read(1) in {b"\n", b"\r"}

    def finish(self, *, status: str, exit_code: int) -> None:
        if self._handle is None:
            raise RuntimeError("Execution log is not open")
        elapsed = time.monotonic() - self.started_monotonic
        with self._lock:
            self._handle.write("\n=== EXECUTION LOG FOOTER ===\n")
            self._handle.write(f"Finished UTC     : {utc_now()}\n")
            self._handle.write(f"Final status     : {status}\n")
            self._handle.write(f"Exit code        : {exit_code}\n")
            self._handle.write(f"Elapsed seconds  : {elapsed:.6f}\n")
            self._handle.flush()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if self._stderr_redirect is not None:
            self._stderr_redirect.__exit__(exc_type, exc, traceback)
        if self._stdout_redirect is not None:
            self._stdout_redirect.__exit__(exc_type, exc, traceback)
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        return False


def execution_log_metadata(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "captures": [
            "stdout",
            "stderr",
            "progress",
            "warnings",
            "structured_stage_logs",
        ],
    }
