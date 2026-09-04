#!/usr/bin/env python3
"""Red proofs for the P1 dedup model: geometry hash, variant, overlay, lineage.

The P1 principles the coordinator set out are only executable if four things
exist. Measured 2026-08-20, before writing any of this, TWO of them did not:

    只接收几何 hash 未命中的        ✅ geometry_hash + add() already did this
    纹理/尺度/姿态 -> variant       ❌ 'variant' appeared 0 times in the module,
                                      and add() SILENTLY DISCARDED the second
                                      copy's attributes on a hash hit
    语言/任务/种子/相机 -> overlay  ❌ no type, no field, nothing
    上游 lineage 必须保留           ⚠️ the field existed; nothing checked it, so
                                      recording a re-packager as the root was
                                      accepted

Every rejection below is asserted to be a ValueError naming its reason, because
a "red" that is really a TypeError is the trap `check_collision` fell into.
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import asset_registry as AR

CRASH = (TypeError, AttributeError, IndexError, KeyError, NameError)
WORK = tempfile.mkdtemp(prefix="dedup_")


class _Reject:
    def __init__(self, needle): self.needle, self.error = needle, None
    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"expected rejection mentioning {self.needle!r}; nothing raised")
        if issubclass(et, CRASH):
            raise AssertionError(
                f"the rejection was a CRASH ({et.__name__}: {ev}), not a judgement\n"
                + "".join(traceback.format_exception(et, ev, tb)))
        if not issubclass(et, ValueError): return False
        if self.needle not in str(ev):
            raise AssertionError(f"rejected for the wrong reason: want {self.needle!r}, got {ev}")
        self.error = ev
        return True


def rejects(n): return _Reject(n)


def _reg(name="r.json"):
    return AR.AssetRegistry(os.path.join(WORK, name))


def _sphere(radius=0.05, sub=3):
    return trimesh.creation.icosphere(subdivisions=sub, radius=radius)


def _write(m, name):
    p = os.path.join(WORK, name); m.export(p); return p


# ---------------------------------------------------------------------------
# 1. the dedup key itself
# ---------------------------------------------------------------------------

def test_scale_rotation_texture_all_collapse_to_one_key():
    """This is the premise the whole P1 rule rests on. Verify, do not assume."""
    m = _sphere()
    base = AR.geometry_hash(_write(m, "v_base.obj"))
    s = m.copy(); s.apply_scale(2.0)
    r = m.copy(); r.apply_transform(trimesh.transformations.rotation_matrix(0.7, [1, 1, 0]))
    t = m.copy(); t.visual = trimesh.visual.TextureVisuals(uv=np.random.rand(len(t.vertices), 2))
    got = {"scale x2": AR.geometry_hash(_write(s, "v_s.obj")),
           "rotated": AR.geometry_hash(_write(r, "v_r.obj")),
           "retextured": AR.geometry_hash(_write(t, "v_t.obj"))}
    for k, v in got.items():
        assert v == base, f"{k} minted a NEW key {v} != {base}: it would be re-imported"
    return {"base": base, **got}


def test_a_genuinely_different_shape_does_not_collapse():
    """The other half: the key must still separate real objects, or 'variant'
    becomes a way of quietly discarding new geometry."""
    a = AR.geometry_hash(_write(_sphere(), "d_sphere.obj"))
    b = AR.geometry_hash(_write(trimesh.creation.box(extents=(0.1, 0.02, 0.02)), "d_box.obj"))
    assert a != b, "a sphere and a thin box got the same key"
    return {"sphere": a, "box": b}


# ---------------------------------------------------------------------------
# 2. variant
# ---------------------------------------------------------------------------

def test_variant_attributes_are_no_longer_silently_discarded():
    """The defect this model exists for, stated as a test."""
    reg = _reg("var.json")
    gh = "a" * 16
    reg.add(gh, source="src", upstream_lineage=["YCB"], license="CC-BY-4.0", scale=1.0)
    reg.add(gh, source="src", upstream_lineage=["YCB"], license="CC-BY-4.0", scale=2.0)
    assert len(reg.entries) == 1, "the 1:2 copy became a second ASSET"
    v = reg.variants_of(gh)
    assert len(v) == 1, f"the 1:2 copy's scale was dropped again: {v}"
    assert list(v.values())[0]["scale"] == 2.0, v
    return v


def test_variant_of_an_unknown_shape_is_refused():
    reg = _reg("var2.json")
    with rejects("variant of unknown geometry_hash") as r:
        reg.add_variant("b" * 16, scale=2.0)
    return str(r.error)


def test_variant_with_an_unknown_attribute_is_refused():
    with rejects("unknown variant attributes") as r:
        AR.variant_key("c" * 16, texture="red.png")     # should be texture_sha256
    return str(r.error)


def test_variant_with_no_distinguishing_attribute_is_refused():
    with rejects("no distinguishing attribute"):
        AR.variant_key("c" * 16)


def test_variant_key_is_stable_and_discriminating():
    k1 = AR.variant_key("d" * 16, scale=2.0)
    k2 = AR.variant_key("d" * 16, scale=2.0)
    k3 = AR.variant_key("d" * 16, scale=2.5)
    assert k1 == k2 and k1 != k3
    return {"scale2.0": k1, "scale2.5": k3}


# ---------------------------------------------------------------------------
# 3. overlay
# ---------------------------------------------------------------------------

def test_overlays_do_not_mint_new_scenes():
    """CONTEXT.md: 一个"新任务"通常只是 overlay."""
    reg = _reg("ov.json")
    # An overlay now requires its scene to be registered first (OVERLAY phase:
    # `add_overlay` used to setdefault the scene into existence).
    sk = reg.register_scene(["counter", "sink", "cabinet"])
    for lang, seed in (("pick up the mug", 0), ("拿起杯子", 0), ("pick up the mug", 7)):
        reg.add_overlay(sk, language=lang, seed=seed)
    assert len(reg.overlays) == 1, "overlays created more than one scene"
    assert len(reg.overlays[sk]) == 3, reg.overlays[sk]
    assert len(reg.entries) == 0, "an overlay leaked into the asset table"
    return {"scene": sk, "n_overlays": len(reg.overlays[sk])}


def test_overlay_with_an_unknown_attribute_is_refused():
    with rejects("unknown overlay attributes") as r:
        AR.overlay_key("e" * 16, lighting="dim")     # lighting is a VARIANT attr
    return str(r.error)


def test_scene_key_is_invariant_to_input_ORDER():
    """Same room, fixtures listed in a different order -> same key.

    ⚠️ This replaces a test that PINNED THE WRONG VALUE. The old version passed
    the SAME position list under two different name orders and asserted the keys
    were equal -- but that pair is two DIFFERENT rooms (counter at A vs sink at
    A), so equality was the wrong answer and the test enforced it. `docs/15 §4`:
    a test that pins a wrong value is worse than no test, because from then on
    the value looks verified. Both directions are now checked.
    """
    pA, pB = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]
    a = AR.scene_key(["counter", "sink"], [pA, pB])
    b = AR.scene_key(["sink", "counter"], [pB, pA])     # same pairing, reordered
    assert a == b, f"input order changed the scene key: {a} != {b}"
    return a


def test_scene_key_IS_sensitive_to_the_pairing():
    """Different room -- sink where the counter was -- must be a different key."""
    pA, pB = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]
    a = AR.scene_key(["counter", "sink"], [pA, pB])
    b = AR.scene_key(["sink", "counter"], [pA, pB])     # sink now at A
    assert a != b, f"two different layouts collapsed to one key {a}"
    return {"counter@A": a, "sink@A": b}


def test_scene_key_refuses_a_mismatched_pairing():
    with rejects("mismatched pairing") as r:
        AR.scene_key(["counter", "sink", "fridge"], [[0, 0, 0], [1, 0, 0]])
    return str(r.error)


def test_every_variant_attr_can_trigger_a_variant():
    """Behavioural coverage of VARIANT_ATTRS -- immune to how add() extracts them.

    The audit found `pose` and `lighting` declared in VARIANT_ATTRS and absent
    from add()'s duplicate path, so a second copy differing only in those was
    silently dropped. A source-text check would have caught that one instance
    and would now be red against the corrected (derived) implementation, so the
    check is behavioural: every attr in the tuple must actually record a variant.
    """
    probe = {"scale": (1.0, 2.0), "texture_sha256": ("aa" * 32, "bb" * 32),
             "pose": ([0, 0, 0, 1], [0, 0, 1, 0]),
             "lighting": ("studio", "outdoor")}
    uncovered = [k for k in AR.VARIANT_ATTRS if k not in probe]
    assert not uncovered, f"this test lacks probes for {uncovered}; add them first"
    bad = []
    for i, k in enumerate(AR.VARIANT_ATTRS):
        r = _reg(f"cov_{i}.json"); gh = f"{i:016x}"
        kw = dict(source="s", upstream_lineage=["YCB"], license="L")
        v0, v1 = probe[k]
        r.add(gh, **{k: v0}, **kw)
        r.add(gh, **{k: v1}, **kw)
        if len(r.variants_of(gh)) != 1:
            bad.append(k)
    assert not bad, f"these VARIANT_ATTRS never record a variant: {bad}"
    return list(AR.VARIANT_ATTRS)


def test_a_second_source_for_one_geometry_is_kept():
    """One shape, two provenances. Measured case: 3 GSO models hash bit-for-bit
    to LIBERO assets, and the registry used to keep only whichever came first."""
    r = _reg("multisrc.json"); gh = "c" * 16
    r.add(gh, source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0")
    r.add(gh, source="gso", upstream_lineage=["Google Scanned Objects"],
          license="CC-BY-4.0")
    al = r.sources_of(gh)
    assert len(al) == 2, al
    assert {a["source"] for a in al} == {"ycb", "gso"}, al
    assert len(r.entries) == 1, "a second source minted a second ASSET"
    return [a["source"] for a in al]


def test_a_repeated_identical_source_does_not_duplicate_the_alias():
    r = _reg("multisrc2.json"); gh = "d" * 16
    kw = dict(source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0")
    r.add(gh, **kw); r.add(gh, **kw); r.add(gh, **kw)
    assert len(r.sources_of(gh)) == 1, r.sources_of(gh)
    return 1


def test_second_source_keeps_its_own_licence():
    """LIBERO's asset licence is UNDECLARED and GSO's is CC BY 4.0 for the SAME
    geometry; which applies depends on which copy you redistribute."""
    r = _reg("lic.json"); gh = "e" * 16
    r.add(gh, source="libero", upstream_lineage=["Google Scanned Objects", "LIBERO"],
          license="UNDECLARED")
    r.add(gh, source="gso", upstream_lineage=["Google Scanned Objects"],
          license="CC-BY-4.0")
    lic = {a["source"]: a["license"] for a in r.sources_of(gh)}
    assert lic == {"libero": "UNDECLARED", "gso": "CC-BY-4.0"}, lic
    return lic


def test_overlays_survive_a_disk_round_trip():
    reg = _reg("ov2.json")
    sk = reg.register_scene(["table"])
    reg.add_overlay(sk, language="x", seed=1)
    reg.add("f" * 16, source="s", upstream_lineage=["YCB"], license="L")
    reg.save()
    back = AR.AssetRegistry(reg.path)
    assert back.overlays == reg.overlays, "overlays lost on reload"
    assert back.scenes == reg.scenes, "scenes lost on reload"
    assert "__overlays__" not in back.entries, "the reserved key leaked into assets"
    assert set(back.entries) == {"f" * 16}
    return {"assets": list(back.entries), "scenes": list(back.overlays)}


def test_unknown_reserved_key_is_refused_on_load():
    import json
    p = os.path.join(WORK, "corrupt.json")
    json.dump({"__something_new__": {}}, open(p, "w"))
    with rejects("unknown reserved-namespace keys") as r:
        AR.AssetRegistry(p)
    return str(r.error)


# ---------------------------------------------------------------------------
# 4. lineage
# ---------------------------------------------------------------------------

def test_a_repackager_recorded_as_its_own_root_is_refused():
    """docs/14 §2: dedup must happen per geometry, not per packager."""
    reg = _reg("lin.json")
    with rejects("RE-PACKAGES") as r:
        reg.add("1" * 16, source="maniskill", upstream_lineage=["ManiSkill"],
                license="CC-BY-NC")
    return str(r.error)


def test_the_same_repackager_is_accepted_with_a_real_root_first():
    reg = _reg("lin2.json")
    e = reg.add("2" * 16, source="maniskill",
                upstream_lineage=["ReplicaCAD", "ManiSkill"], license="CC-BY-NC")
    assert e["upstream_lineage"][0] == "ReplicaCAD"
    return e["upstream_lineage"]


def test_every_repackager_in_the_table_is_actually_refused():
    """The table is only worth having if every row is live."""
    reg = _reg("lin3.json")
    missed = []
    for i, name in enumerate(AR.REPACKAGERS):
        try:
            reg.add(f"{i:016x}", source=name, upstream_lineage=[name], license="L")
            missed.append(name)
        except ValueError:
            pass
    assert not missed, f"these re-packagers were accepted as their own root: {missed}"
    return sorted(AR.REPACKAGERS)


def test_derived_chain_walks_to_the_root():
    reg = _reg("lin4.json")
    reg.add("a" * 16, source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0")
    reg.add("b" * 16, source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0",
            derived_from="a" * 16)
    reg.add("c" * 16, source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0",
            derived_from="b" * 16)
    chain = reg.lineage_chain("c" * 16)
    assert chain == ["c" * 16, "b" * 16, "a" * 16], chain
    return chain


def test_a_broken_lineage_pointer_is_refused():
    reg = _reg("lin5.json")
    reg.add("d" * 16, source="ycb", upstream_lineage=["YCB"], license="L",
            derived_from="9" * 16)
    with rejects("lineage broken") as r:
        reg.lineage_chain("d" * 16)
    return str(r.error)


def test_a_lineage_cycle_is_refused_not_hung():
    reg = _reg("lin6.json")
    reg.add("e" * 16, source="s", upstream_lineage=["YCB"], license="L", derived_from="f" * 16)
    reg.add("f" * 16, source="s", upstream_lineage=["YCB"], license="L", derived_from="e" * 16)
    with rejects("cycle") as r:
        reg.lineage_chain("e" * 16)
    return str(r.error)


# ---------------------------------------------------------------------------
# 5. the P1 acceptance rule
# ---------------------------------------------------------------------------

def test_accept_if_new_reports_which_happened():
    reg = _reg("acc.json")
    kw = dict(source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0")
    a, _ = reg.accept_if_new("7" * 16, **kw)
    b, _ = reg.accept_if_new("7" * 16, **kw)
    assert a is True and b is False, (a, b)
    return {"first": a, "second": b}


# ---------------------------------------------------------------------------
# mutation proofs
# ---------------------------------------------------------------------------

def mutate_repackager_table():
    """Empty the table: recording ManiSkill as its own root must be accepted."""
    saved = dict(AR.REPACKAGERS)
    try:
        AR.REPACKAGERS.clear()
        reg = _reg("mut1.json")
        reg.add("8" * 16, source="maniskill", upstream_lineage=["ManiSkill"], license="L")
        return True
    except ValueError:
        return False
    finally:
        AR.REPACKAGERS.update(saved)


def mutate_variant_recording():
    """Restore the old discard-on-hit behaviour: the scale must be lost again."""
    reg = _reg("mut2.json")
    gh = "9" * 16
    reg.add(gh, source="s", upstream_lineage=["YCB"], license="L", scale=1.0)
    real = AR.AssetRegistry.add_variant
    try:
        AR.AssetRegistry.add_variant = lambda self, gh, **kw: None
        reg.add(gh, source="s", upstream_lineage=["YCB"], license="L", scale=2.0)
        return len(reg.variants_of(gh)) == 0
    finally:
        AR.AssetRegistry.add_variant = real


def mutate_variant_attr_coverage():
    """Shrink the extraction back to the hand-listed pair: pose must be dropped."""
    real = AR.VARIANT_ATTRS
    try:
        AR.VARIANT_ATTRS = ("scale", "texture_sha256")
        r = _reg("mut_cov.json"); gh = "7" * 15 + "a"
        kw = dict(source="s", upstream_lineage=["YCB"], license="L")
        r.add(gh, pose=[0, 0, 0, 1], **kw)
        r.add(gh, pose=[0, 0, 1, 0], **kw)
        return len(r.variants_of(gh)) == 0
    finally:
        AR.VARIANT_ATTRS = real


def mutate_source_alias_recording():
    """Neutralise the alias recorder: the second source must vanish again."""
    real = AR.AssetRegistry._record_source_alias
    try:
        AR.AssetRegistry._record_source_alias = lambda self, *a, **k: False
        r = _reg("mut_src.json"); gh = "6" * 16
        r.add(gh, source="ycb", upstream_lineage=["YCB"], license="L")
        r.add(gh, source="gso", upstream_lineage=["Google Scanned Objects"], license="L")
        return {a["source"] for a in r.sources_of(gh)} == {"ycb"}
    finally:
        AR.AssetRegistry._record_source_alias = real


def main():
    npass = nfail = 0
    print("=" * 76); print("RED / GREEN —— geometry hash / variant / overlay / lineage"); print("=" * 76)
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            out = fn()
            print(f"  PASS  {name}")
            if out is not None:
                print(f"          -> {out}")
            npass += 1
        except Exception as exc:
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc(); nfail += 1
    print(f"\n{npass} passed, {nfail} failed")
    print("\n" + "=" * 76); print("MUTATION PROOF"); print("=" * 76)
    bad = 0
    for label, fn in (("repackager-table", mutate_repackager_table),
                      ("variant-recording", mutate_variant_recording),
                      ("variant-attr-coverage", mutate_variant_attr_coverage),
                      ("source-alias-recording", mutate_source_alias_recording)):
        try:
            got = fn()
        except Exception as exc:
            got = f"ERROR {type(exc).__name__}: {exc}"
        if got is True:
            print(f"  OK    {label:<20} defect returns once the mechanism is removed")
        else:
            print(f"  ⚠ DECORATION? {label:<20} {got}"); bad += 1
    print(f"\nmutation proof: {bad} mechanism(s) look decorative")
    return 1 if (nfail or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
