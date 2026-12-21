from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hashing import sha256_json
from .io import atomic_write_json
from .status import CellStatus


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class CacheKey:
    namespace: str
    task_id: str
    split_id: str
    model_id: str
    config_hash: str

    @property
    def digest(self) -> str:
        return sha256_json(asdict(self))[:24]


@dataclass(frozen=True)
class StatusRecord:
    cell_id: str
    status: CellStatus
    updated_at_utc: str
    detail: str
    artifact_path: str | None = None
    artifact_sha256: str | None = None


class StatusRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records: dict[str, StatusRecord] = {}

    def set(
        self,
        *,
        cell_id: str,
        status: CellStatus,
        detail: str,
        artifact_path: str | None = None,
        artifact_sha256: str | None = None,
    ) -> None:
        self.records[cell_id] = StatusRecord(
            cell_id=cell_id,
            status=status,
            updated_at_utc=utc_now(),
            detail=detail,
            artifact_path=artifact_path,
            artifact_sha256=artifact_sha256,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "updated_at_utc": utc_now(),
            "record_count": len(self.records),
            "records": [
                {**asdict(record), "status": record.status.value}
                for record in sorted(self.records.values(), key=lambda item: item.cell_id)
            ],
        }

    def write(self) -> None:
        atomic_write_json(self.path, self.to_json())
