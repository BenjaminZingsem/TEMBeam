"""Deterministic migrations for canonical scene and result payloads.

Migrations operate on decoded JSON objects before Pydantic validation.  They
never mutate or alias the caller's payload, never infer an unknown schema
version, and add only fields whose meaning is unambiguous for the target
schema.  The root ``schema_migrations`` field is intended to be declared as a
typed field by every schema version that can contain migrated artifacts; it is
not an escape hatch for otherwise-forbidden metadata.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import Field

from .base import StrictModel


SCHEMA_VERSION_1_0 = "1.0"
SCHEMA_VERSION_1_1 = "1.1"
CURRENT_SCHEMA_VERSION = SCHEMA_VERSION_1_1

SCENE_1_0_TO_1_1_MIGRATION = (
    "scene_1_0_to_1_1_add_aperture_intersection_output"
)
RESULT_1_0_TO_1_1_MIGRATION = (
    "result_1_0_to_1_1_add_aperture_intersection_events"
)


class SchemaMigrationError(ValueError):
    """Raised when a payload cannot be migrated without guessing its meaning."""


class SchemaMigrationRecord(StrictModel):
    """A deterministic root-level record of one applied schema migration."""

    name: str = Field(min_length=1)
    source_schema_version: str = Field(min_length=1)
    target_schema_version: str = Field(min_length=1)


_SCENE_MIGRATION_RECORD = SchemaMigrationRecord(
    name=SCENE_1_0_TO_1_1_MIGRATION,
    source_schema_version=SCHEMA_VERSION_1_0,
    target_schema_version=SCHEMA_VERSION_1_1,
).model_dump(mode="json")

_RESULT_MIGRATION_RECORD = SchemaMigrationRecord(
    name=RESULT_1_0_TO_1_1_MIGRATION,
    source_schema_version=SCHEMA_VERSION_1_0,
    target_schema_version=SCHEMA_VERSION_1_1,
).model_dump(mode="json")

_SUPPORTED_SOURCE_VERSIONS = frozenset(
    {SCHEMA_VERSION_1_0, SCHEMA_VERSION_1_1}
)


def _copy_json_object(payload: dict[str, Any], *, artifact: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SchemaMigrationError(f"{artifact} payload must be a JSON object")
    return deepcopy(payload)


def _read_source_version(payload: dict[str, Any], *, artifact: str) -> str:
    if "schema_version" not in payload:
        raise SchemaMigrationError(f"{artifact} payload is missing schema_version")
    source_version = payload["schema_version"]
    if type(source_version) is not str:
        raise SchemaMigrationError(
            f"{artifact} schema_version must be a string, got "
            f"{type(source_version).__name__}"
        )
    if source_version not in _SUPPORTED_SOURCE_VERSIONS:
        raise SchemaMigrationError(
            f"unsupported {artifact} schema_version {source_version!r}; "
            f"supported versions are {sorted(_SUPPORTED_SOURCE_VERSIONS)!r}"
        )
    return source_version


def _validate_target_version(target_version: str, *, artifact: str) -> None:
    if type(target_version) is not str:
        raise SchemaMigrationError(
            f"target {artifact} schema version must be a string"
        )
    if target_version != CURRENT_SCHEMA_VERSION:
        raise SchemaMigrationError(
            f"unsupported target {artifact} schema_version {target_version!r}; "
            f"the current target is {CURRENT_SCHEMA_VERSION!r}"
        )


def _require_absent(payload: dict[str, Any], field: str, *, artifact: str) -> None:
    if field in payload:
        raise SchemaMigrationError(
            f"{artifact} {SCHEMA_VERSION_1_0} payload unexpectedly contains "
            f"target-only field {field!r}"
        )


def _migrate_scene_1_0_to_1_1(payload: dict[str, Any]) -> dict[str, Any]:
    _require_absent(payload, "schema_migrations", artifact="scene")

    outputs = payload.get("outputs")
    if outputs is None and "outputs" not in payload:
        outputs = {}
        payload["outputs"] = outputs
    if not isinstance(outputs, dict):
        raise SchemaMigrationError("scene outputs must be a JSON object when present")
    _require_absent(
        outputs,
        "aperture_intersection_events",
        artifact="scene outputs",
    )
    outputs["aperture_intersection_events"] = False
    payload["schema_version"] = SCHEMA_VERSION_1_1
    payload["schema_migrations"] = [deepcopy(_SCENE_MIGRATION_RECORD)]
    return payload


def migrate_scene_payload(
    payload: dict[str, Any],
    *,
    target_version: str = CURRENT_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Return a deep-copied scene migrated to ``target_version``.

    Version 1.1 inputs are returned semantically unchanged (but still deeply
    copied), making repeated migration calls idempotent.  Malformed, missing,
    unknown, and future versions are rejected rather than coerced.
    """

    _validate_target_version(target_version, artifact="scene")
    migrated = _copy_json_object(payload, artifact="scene")
    source_version = _read_source_version(migrated, artifact="scene")
    if source_version == target_version:
        return migrated
    if (source_version, target_version) == (
        SCHEMA_VERSION_1_0,
        SCHEMA_VERSION_1_1,
    ):
        return _migrate_scene_1_0_to_1_1(migrated)
    raise SchemaMigrationError(
        f"no scene migration path from {source_version!r} to {target_version!r}"
    )


def _migrate_result_1_0_to_1_1(payload: dict[str, Any]) -> dict[str, Any]:
    for field in (
        "schema_migrations",
        "aperture_intersection_events",
    ):
        _require_absent(payload, field, artifact="result")

    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        raise SchemaMigrationError("result provenance must be a JSON object")
    provenance_version = _read_source_version(provenance, artifact="result provenance")
    if provenance_version != SCHEMA_VERSION_1_0:
        raise SchemaMigrationError(
            "result 1.0 provenance.schema_version must also be '1.0'"
        )
    complete_input = provenance.get("complete_input")
    if not isinstance(complete_input, dict):
        raise SchemaMigrationError(
            "result provenance.complete_input must be a scene JSON object"
        )
    complete_input_version = _read_source_version(
        complete_input,
        artifact="result provenance.complete_input scene",
    )
    if complete_input_version != SCHEMA_VERSION_1_0:
        raise SchemaMigrationError(
            "result 1.0 provenance.complete_input schema_version must also be '1.0'"
        )

    provenance["complete_input"] = _migrate_scene_1_0_to_1_1(complete_input)
    provenance["schema_version"] = SCHEMA_VERSION_1_1
    payload["aperture_intersection_events"] = []
    payload["schema_version"] = SCHEMA_VERSION_1_1
    payload["schema_migrations"] = [deepcopy(_RESULT_MIGRATION_RECORD)]
    return payload


def _validate_current_result_version_coherence(payload: dict[str, Any]) -> None:
    """Reject a partially migrated current result instead of silently repairing it."""

    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        raise SchemaMigrationError("result provenance must be a JSON object")
    provenance_version = _read_source_version(provenance, artifact="result provenance")
    if provenance_version != SCHEMA_VERSION_1_1:
        raise SchemaMigrationError(
            "result 1.1 provenance.schema_version must also be '1.1'"
        )
    complete_input = provenance.get("complete_input")
    if not isinstance(complete_input, dict):
        raise SchemaMigrationError(
            "result provenance.complete_input must be a scene JSON object"
        )
    complete_input_version = _read_source_version(
        complete_input,
        artifact="result provenance.complete_input scene",
    )
    if complete_input_version != SCHEMA_VERSION_1_1:
        raise SchemaMigrationError(
            "result 1.1 provenance.complete_input schema_version must also be '1.1'"
        )


def migrate_result_payload(
    payload: dict[str, Any],
    *,
    target_version: str = CURRENT_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Return a deep-copied result migrated to ``target_version``.

    The embedded ``provenance.complete_input`` scene is migrated independently
    and therefore carries its own scene-migration record.  The result's
    provenance schema version advances with that embedded scene.
    """

    _validate_target_version(target_version, artifact="result")
    migrated = _copy_json_object(payload, artifact="result")
    source_version = _read_source_version(migrated, artifact="result")
    if source_version == target_version:
        _validate_current_result_version_coherence(migrated)
        return migrated
    if (source_version, target_version) == (
        SCHEMA_VERSION_1_0,
        SCHEMA_VERSION_1_1,
    ):
        return _migrate_result_1_0_to_1_1(migrated)
    raise SchemaMigrationError(
        f"no result migration path from {source_version!r} to {target_version!r}"
    )


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "RESULT_1_0_TO_1_1_MIGRATION",
    "SCENE_1_0_TO_1_1_MIGRATION",
    "SCHEMA_VERSION_1_0",
    "SCHEMA_VERSION_1_1",
    "SchemaMigrationError",
    "SchemaMigrationRecord",
    "migrate_result_payload",
    "migrate_scene_payload",
]
