#!/usr/bin/env python3
"""H1a-3 F1: an explicit object_id_alias_of is the ONLY way past the dedup door."""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

import asset_registry as AR

GH = "83dc0861b73141e6"


def _record(ledger, oid, geometry_hash=GH, alias=None):
    kwargs = {}
    if alias is not None:
        kwargs["object_id_alias_of"] = alias
    return AR.record_ingested_asset_identity(
        ledger,
        record_prefix=f"ycb:{oid}",
        source="ycb",
        benchmark="YCB",
        upstream_lineage=["YCB"],
        geometry_hash=geometry_hash,
        collision_hash="7446b2264c9361d0",
        object_id_namespace="YCB",
        canonical_object_id=oid,
        source_object_id=oid,
        **kwargs)


def test_same_geometry_without_an_alias_is_still_refused():
    ledger = AR.IdentityLedger(":memory:")
    first = _record(ledger, "037-a_scissors")
    assert first[0].status != AR.REFUSED
    with pytest.raises(ValueError, match="object_id_alias_of"):
        _record(ledger, "037_scissors")


def test_correct_alias_is_accepted_and_recorded():
    ledger = AR.IdentityLedger(":memory:")
    _record(ledger, "037-a_scissors")
    verdicts = _record(ledger, "037_scissors", alias="YCB:037-a_scissors")
    assert verdicts[0].status == AR.SAME_FAMILY
    aliases = ledger.object_aliases(verdicts[0].family_key)
    ids = {str(a.get("source_object_id")) for a in aliases}
    assert {"037-a_scissors", "037_scissors"} <= ids, aliases


def test_unknown_alias_target_is_refused():
    ledger = AR.IdentityLedger(":memory:")
    _record(ledger, "037-a_scissors")
    with pytest.raises(ValueError, match="object_id_alias_of"):
        _record(ledger, "037_scissors", alias="YCB:not_an_asset")


def test_alias_parameter_defaults_to_none():
    import inspect
    sig = inspect.signature(AR.record_ingested_asset_identity)
    assert sig.parameters["object_id_alias_of"].default is None
