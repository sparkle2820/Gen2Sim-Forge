"""Behavioural proofs that real importers cannot bypass IdentityLedger."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import asset_registry as AR


def _bridge():
    bridge = getattr(AR, "record_ingested_asset_identity", None)
    assert callable(bridge), (
        "real YCB/GSO importers still have no executable IdentityLedger bridge")
    return bridge


def test_ingested_object_collision_and_coacd_are_one_atomic_identity_batch(tmp_path):
    bridge = _bridge()
    path = tmp_path / "identity.json"
    ledger = AR.IdentityLedger(str(path))
    verdicts = bridge(
        ledger,
        record_prefix="ycb:003_cracker_box",
        source="ycb",
        benchmark="YCB",
        upstream_lineage=["YCB"],
        geometry_hash="a" * 16,
        collision_hash="b" * 16,
        object_id_namespace="YCB",
        canonical_object_id="003_cracker_box",
        source_object_id="003_cracker_box",
    )
    assert [v.status for v in verdicts] == [AR.DISTINCT, AR.DISTINCT, AR.DERIVED]
    back = AR.IdentityLedger(str(path))
    assert back.summary()["geometry_families"] == 1
    assert back.summary()["collision_families"] == 1
    assert back.summary()["derived_artifacts"] == 1


def test_ingest_identity_batch_rolls_back_on_canonical_id_conflict(tmp_path):
    bridge = _bridge()
    ledger = AR.IdentityLedger(str(tmp_path / "identity.json"))
    common = dict(
        source="ycb", benchmark="YCB", upstream_lineage=["YCB"],
        object_id_namespace="YCB", canonical_object_id="003_cracker_box",
        source_object_id="003_cracker_box",
    )
    bridge(
        ledger, record_prefix="first", geometry_hash="a" * 16,
        collision_hash="b" * 16, **common)
    before = ledger.summary()
    with pytest.raises(ValueError, match="REFUSED"):
        bridge(
            ledger, record_prefix="conflict", geometry_hash="c" * 16,
            collision_hash="d" * 16, **common)
    assert ledger.summary() == before
    assert "geometry:" + "c" * 16 not in ledger.state["geometry_families"]


def test_importer_identity_path_is_deterministic_and_overrideable(tmp_path):
    resolver = getattr(AR, "identity_ledger_path", None)
    assert callable(resolver), "importers have no deterministic identity ledger path"
    registry = tmp_path / "registry.json"
    assert resolver(str(registry), None) == str(tmp_path / "registry.identity.json")
    explicit = tmp_path / "other.json"
    assert resolver(str(registry), str(explicit)) == str(explicit)


def test_real_importers_call_the_bridge():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("ingest_ycb.py", "ingest_gso.py"):
        text = open(os.path.join(here, name), encoding="utf-8").read()
        assert "record_ingested_asset_identity(" in text, (
            f"{name} still writes only the compatibility AssetRegistry")


def test_real_importers_admit_identity_before_mutating_compat_registry():
    """A refused identity must not leak into a later compatibility save."""
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("ingest_ycb.py", "ingest_gso.py"):
        text = open(os.path.join(here, name), encoding="utf-8").read()
        bridge = text.index("AR.record_ingested_asset_identity(")
        compat = min(
            pos for needle in ("registry.add(", "reg.add(")
            if (pos := text.find(needle, bridge)) >= 0
        )
        assert bridge < compat, (
            f"{name} mutates AssetRegistry before authoritative identity admission")
