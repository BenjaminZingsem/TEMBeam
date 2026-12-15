"""JSON Schema generation for canonical versioned interchange products."""

from __future__ import annotations

import json
from pathlib import Path

from .reports import SimulationResult
from .simulation import Simulation


def scene_json_schema() -> dict:
    schema = Simulation.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://tembeam.org/schemas/scene-1.1.schema.json"
    schema["title"] = "TEMBeam scene schema 1.1"
    return schema


def export_scene_json_schema(path: str | Path) -> None:
    Path(path).write_text(json.dumps(scene_json_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def result_json_schema() -> dict:
    """Return the canonical JSON Schema for a version 1.1 simulation result."""

    schema = SimulationResult.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://tembeam.org/schemas/result-1.1.schema.json"
    schema["title"] = "TEMBeam simulation result schema 1.1"
    return schema


def export_result_json_schema(path: str | Path) -> None:
    """Write the canonical result schema with deterministic formatting."""

    Path(path).write_text(
        json.dumps(result_json_schema(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
