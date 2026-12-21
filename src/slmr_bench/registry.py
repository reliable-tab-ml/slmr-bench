from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_registry(path: Path, collection: str, id_field: str = "id") -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values = payload.get(collection)
    if not isinstance(values, list):
        raise ValueError(f"{collection!r} must be a list")
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, dict) or id_field not in value:
            raise ValueError(f"each {collection} entry needs {id_field!r}")
        identifier = str(value[id_field])
        if identifier in seen:
            raise ValueError(f"duplicate {collection} identifier: {identifier}")
        seen.add(identifier)
    return values
