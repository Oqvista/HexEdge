"""The committed JSON Schema files in ``recorder/schemas/`` (generated from :mod:`.models`)."""

from __future__ import annotations

import json
from pathlib import Path

from .. import RECORDER_ROOT
from .models import SCHEMA_FILES, json_schemas

SCHEMAS_DIR = RECORDER_ROOT / "schemas"


def _render(schema: dict) -> str:
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"


def write_schema_files(directory: Path = SCHEMAS_DIR) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for key, schema in json_schemas().items():
        p = directory / SCHEMA_FILES[key]
        p.write_text(_render(schema), encoding="utf-8", newline="\n")
        out.append(p)
    return out


def check_schema_files(directory: Path = SCHEMAS_DIR) -> list[str]:
    """Names of schema files that are missing or differ from the models."""
    stale = []
    for key, schema in json_schemas().items():
        p = directory / SCHEMA_FILES[key]
        if not p.exists() or p.read_text(encoding="utf-8") != _render(schema):
            stale.append(p.name)
    return stale
