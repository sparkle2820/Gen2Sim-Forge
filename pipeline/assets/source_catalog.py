#!/usr/bin/env python3
"""Fail-closed catalog contracts for external OVERLAY and DATA sources.

This is deliberately separate from :mod:`asset_registry`.  The registry owns
geometry/scene identity.  This module owns whether an external project's task,
appearance, or real-trajectory metadata is sufficiently evidenced and routed to
the correct layer to be admitted to the pipeline catalog.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

from appearance_manifest import APPEARANCE_KINDS

PASS = "PASS"
REFUSED = "REFUSED"
BLOCKED = "BLOCKED"
INCOMPLETE = "INCOMPLETE"
ERROR = "ERROR"
STATUSES = frozenset({PASS, REFUSED, BLOCKED, INCOMPLETE, ERROR})
LAYERS = frozenset({"ROOT", "SCENE", "VARIANT", "OVERLAY", "APPEARANCE", "DATA"})
APPEARANCE_CONTENT_KINDS = frozenset(APPEARANCE_KINDS)
DATA_CONTRACT_FIELDS = frozenset({
    "embodiment", "robot_interface", "camera_config", "action_schema",
    "modalities", "temporal_alignment", "provenance", "license_policy",
})
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^20[0-9]{2}-[01][0-9]-[0-3][0-9]$")


@dataclass(frozen=True)
class SourceVerdict:
    source_id: str
    status: str
    errors: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CatalogVerdict:
    catalog: str
    status: str
    source_verdicts: tuple[SourceVerdict, ...] = field(default_factory=tuple)
    status_counts: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True means structurally adjudicated, not necessarily all PASS."""
        return not self.errors

    @property
    def all_pass(self) -> bool:
        return self.ok and self.status == PASS


def load_catalog(path: str | Path) -> Mapping[str, Any]:
    """Load one JSON catalog, refusing malformed or non-object documents."""
    catalog_path = Path(path)
    try:
        payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load catalog {catalog_path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"catalog {catalog_path} must contain a JSON object")
    return payload


def _catalog_status(verdicts: Sequence[SourceVerdict], errors: Sequence[str]) -> str:
    if errors:
        return INCOMPLETE
    statuses = {verdict.status for verdict in verdicts}
    for status in (ERROR, REFUSED, INCOMPLETE, BLOCKED):
        if status in statuses:
            return status
    return PASS


def validate_catalog(payload: Mapping[str, Any]) -> CatalogVerdict:
    """Validate a complete source catalog, including coverage-level invariants."""
    errors: list[str] = []
    catalog = str(payload.get("catalog") or "<missing-catalog>")
    if payload.get("schema_version") != 1:
        errors.append("schema_version must be exactly 1")
    if catalog not in {"OVERLAY", "DATA"}:
        errors.append("catalog must be OVERLAY or DATA")
    if not _DATE.match(str(payload.get("accessed_utc") or "")):
        errors.append("accessed_utc must be YYYY-MM-DD")

    sources = payload.get("sources")
    verdicts: list[SourceVerdict] = []
    seen: set[str] = set()
    if not isinstance(sources, list) or not sources:
        errors.append("sources must contain at least one source record")
    else:
        for i, source in enumerate(sources):
            if not isinstance(source, Mapping):
                errors.append(f"sources[{i}] must be an object")
                continue
            source_id = str(source.get("source_id") or "")
            if not source_id:
                errors.append(f"sources[{i}].source_id is required")
            elif source_id in seen:
                errors.append(f"duplicate source_id {source_id!r}")
            seen.add(source_id)
            if catalog in {"OVERLAY", "DATA"} and source.get("scope") != catalog:
                errors.append(
                    f"sources[{i}] {source_id!r} has scope={source.get('scope')!r}; "
                    f"expected {catalog!r}")
            verdict = validate_source(source)
            verdicts.append(verdict)
            errors.extend(f"sources[{i}] {source_id!r}: {e}" for e in verdict.errors)

    counts = tuple(
        (status, sum(verdict.status == status for verdict in verdicts))
        for status in sorted(STATUSES)
    )
    return CatalogVerdict(
        catalog=catalog,
        status=_catalog_status(verdicts, errors),
        source_verdicts=tuple(verdicts),
        status_counts=counts,
        errors=tuple(errors),
    )


def _evidence_errors(record: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    evidence = record.get("official_evidence")
    if not isinstance(evidence, list) or not evidence:
        return ["official_evidence must contain at least one primary source"]
    for i, item in enumerate(evidence):
        if not isinstance(item, Mapping):
            errors.append(f"official_evidence[{i}] must be an object")
            continue
        url = str(item.get("url") or "")
        accessed = str(item.get("accessed_utc") or "")
        revision = str(item.get("revision") or "")
        digest = str(item.get("sha256") or "")
        claim = str(item.get("claim") or "")
        if not url.startswith(("https://", "http://")):
            errors.append(f"official_evidence[{i}].url must be HTTP(S)")
        if not _DATE.match(accessed):
            errors.append(f"official_evidence[{i}].accessed_utc must be YYYY-MM-DD")
        if not (_HEX40.match(revision)
                or (revision.startswith("content-sha256:")
                    and _HEX64.match(revision.removeprefix("content-sha256:")))):
            errors.append(
                f"official_evidence[{i}].revision must pin a 40-hex commit "
                "or content-sha256:<64-hex>, not a moving branch")
        if not _HEX64.match(digest):
            errors.append(f"official_evidence[{i}].sha256 must be 64 lowercase hex")
        if not claim:
            errors.append(f"official_evidence[{i}].claim is required")
    return errors


def _data_contract_errors(component: Mapping[str, Any], index: int) -> list[str]:
    contract = component.get("data_contract")
    if not isinstance(contract, Mapping):
        return [f"components[{index}].data_contract is required for DATA"]
    missing = sorted(
        key for key in DATA_CONTRACT_FIELDS
        if key not in contract or contract[key] in (None, "", [])
    )
    if not missing:
        return []
    return [
        f"components[{index}].data_contract missing {missing}; image files "
        "without action_schema/temporal alignment are not VLA-aligned "
        "demonstrations"
    ]


def _routing_errors(
        component: Mapping[str, Any], index: int) -> tuple[list[str], bool]:
    """Return routing errors and whether the record must be actively refused."""
    errors: list[str] = []
    refused = False
    kinds = component.get("content_kinds") or []
    layer = component.get("layer")
    if "physical_geometry" in kinds and layer != "ROOT":
        refused = True
        errors.append(
            f"components[{index}] carries physical_geometry but layer={layer!r}; "
            "physical geometry must route to ROOT and the eight asset gates")
    appearance_kinds = sorted(set(kinds) & APPEARANCE_CONTENT_KINDS)
    if appearance_kinds and layer != "APPEARANCE":
        refused = True
        errors.append(
            f"components[{index}] carries {appearance_kinds}, which belongs "
            "to APPEARANCE and must attach to an existing mesh/scene; it "
            "cannot be a MuJoCo geometry ROOT")
    if layer == "APPEARANCE":
        if component.get("geometry_policy") != "appearance_only":
            errors.append(
                f"components[{index}] APPEARANCE requires "
                "geometry_policy='appearance_only'")
        if not component.get("base"):
            errors.append(
                f"components[{index}] APPEARANCE requires an existing base key/source")
    if layer == "OVERLAY":
        if component.get("geometry_policy") != "no_new_geometry":
            errors.append(
                f"components[{index}] OVERLAY requires "
                "geometry_policy='no_new_geometry'")
        if not component.get("base"):
            errors.append(
                f"components[{index}] OVERLAY requires an existing base benchmark/scene")
    if layer == "VARIANT":
        if component.get("geometry_policy") != "no_new_geometry":
            errors.append(
                f"components[{index}] VARIANT requires "
                "geometry_policy='no_new_geometry'")
        if not component.get("base"):
            errors.append(
                f"components[{index}] VARIANT requires an existing geometry base")
    if layer == "SCENE" and component.get("geometry_policy") != "scene_key_required":
        errors.append(
            f"components[{index}] SCENE requires "
            "geometry_policy='scene_key_required'")
    if layer == "ROOT":
        if component.get("geometry_policy") != "requires_root_ingest":
            errors.append(
                f"components[{index}] ROOT requires "
                "geometry_policy='requires_root_ingest'")
        if component.get("status") == PASS and not component.get("gate_suite"):
            errors.append(
                f"components[{index}] ROOT PASS requires gate_suite evidence")
    if layer == "DATA":
        if component.get("geometry_policy") not in {
                "no_sim_geometry", "reference_existing_geometry"}:
            errors.append(
                f"components[{index}] DATA geometry_policy must be "
                "'no_sim_geometry' or 'reference_existing_geometry'")
        if (component.get("geometry_policy") == "reference_existing_geometry"
                and not component.get("geometry_lineage")):
            errors.append(
                f"components[{index}] DATA references geometry but lacks geometry_lineage")
        errors.extend(_data_contract_errors(component, index))
    return errors, refused


def validate_source(record: Mapping[str, Any]) -> SourceVerdict:
    """Validate one source record without turning absent fields into PASS."""
    source_id = str(record.get("source_id") or "<missing-source-id>")
    errors = _evidence_errors(record)
    evidence = record.get("official_evidence")
    refused = False
    licenses = record.get("licenses")
    if not isinstance(licenses, Mapping) or not licenses:
        errors.append("licenses must map code/data/assets/appearance scopes explicitly")
    components = record.get("components")
    if not isinstance(components, list) or not components:
        errors.append("components must contain at least one explicitly routed component")
    else:
        for i, component in enumerate(components):
            if not isinstance(component, Mapping):
                errors.append(f"components[{i}] must be an object")
                continue
            layer = component.get("layer")
            component_status = str(component.get("status") or INCOMPLETE)
            license_scope = str(component.get("license_scope") or "")
            refs = component.get("evidence_refs")
            if (not isinstance(refs, list) or not refs
                    or not all(isinstance(x, int) for x in refs)):
                errors.append(
                    f"components[{i}].evidence_refs must be a non-empty list of indices")
            elif isinstance(evidence, list):
                dangling = [x for x in refs if x < 0 or x >= len(evidence)]
                if dangling:
                    errors.append(
                        f"components[{i}].evidence_refs contains dangling indices {dangling}")
            if layer not in LAYERS:
                errors.append(f"components[{i}].layer {layer!r} is not one of {sorted(LAYERS)}")
            if component_status not in STATUSES:
                errors.append(
                    f"components[{i}].status {component_status!r} is not one of "
                    f"{sorted(STATUSES)}")
            if component_status == REFUSED and not component.get("refusal_reason"):
                errors.append(f"components[{i}] REFUSED requires refusal_reason")
            if component_status == BLOCKED:
                if not component.get("blocker"):
                    errors.append(f"components[{i}] BLOCKED requires blocker")
                if not component.get("unblock_action"):
                    errors.append(f"components[{i}] BLOCKED requires unblock_action")
            if component_status == INCOMPLETE and not component.get("missing_fields"):
                errors.append(f"components[{i}] INCOMPLETE requires missing_fields")
            if component_status == ERROR and not component.get("error"):
                errors.append(f"components[{i}] ERROR requires error")
            if not license_scope:
                errors.append(f"components[{i}].license_scope is required")
            elif isinstance(licenses, Mapping):
                if license_scope not in licenses:
                    errors.append(
                        f"components[{i}].license_scope {license_scope!r} is absent "
                        "from licenses")
                elif (component_status == PASS
                      and str(licenses[license_scope]).upper() in {
                          "UNKNOWN", "UNDECLARED", "PER_SUBSET_UNRESOLVED"}):
                    errors.append(
                        f"components[{i}] PASS uses {license_scope} license "
                        f"{licenses[license_scope]!r}; UNKNOWN/UNDECLARED content "
                        "cannot be admitted as PASS")
            if (record.get("status") == PASS
                    and component.get("counts_toward_scope") is True
                    and component_status != PASS):
                errors.append(
                    f"components[{i}] is a scope component with status "
                    f"{component_status}; source cannot declare PASS")
            routing_errors, routing_refused = _routing_errors(component, i)
            errors.extend(routing_errors)
            refused = refused or routing_refused
    declared = str(record.get("status") or INCOMPLETE)
    if declared not in STATUSES:
        errors.append(f"status {declared!r} is not one of {sorted(STATUSES)}")
    if declared == REFUSED and not record.get("refusal_reason"):
        errors.append("REFUSED requires refusal_reason")
    if declared == BLOCKED:
        if not record.get("blocker"):
            errors.append("BLOCKED requires blocker")
        if not record.get("unblock_action"):
            errors.append("BLOCKED requires unblock_action")
    if declared == INCOMPLETE and not record.get("missing_fields"):
        errors.append("INCOMPLETE requires missing_fields")
    if declared == ERROR and not record.get("error"):
        errors.append("ERROR requires error")
    return SourceVerdict(
        source_id=source_id,
        status=REFUSED if refused else (declared if not errors else INCOMPLETE),
        errors=tuple(errors),
    )


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed validator for OVERLAY/DATA source catalogs")
    parser.add_argument("catalogs", nargs="+", type=Path)
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help="also fail when an explicitly adjudicated source is not PASS",
    )
    args = parser.parse_args(argv)
    exit_code = 0
    for path in args.catalogs:
        try:
            verdict = validate_catalog(load_catalog(path))
        except ValueError as exc:
            print(json.dumps({
                "path": str(path), "status": ERROR, "errors": [str(exc)]
            }, sort_keys=True))
            exit_code = max(exit_code, 2)
            continue
        result = {
            "path": str(path),
            "catalog": verdict.catalog,
            "status": verdict.status,
            "structurally_valid": verdict.ok,
            "status_counts": dict(verdict.status_counts),
            "errors": list(verdict.errors),
        }
        print(json.dumps(result, sort_keys=True))
        if not verdict.ok:
            exit_code = max(exit_code, 2)
        elif args.require_pass and not verdict.all_pass:
            exit_code = max(exit_code, 3)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(_main())
