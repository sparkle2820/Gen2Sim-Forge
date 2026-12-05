#!/usr/bin/env python3
"""Red proofs for the OVERLAY phase: scene overlays and the appearance layer.

Two things are being defended here.

**Overlays must attach to something real.** `add_overlay` used `setdefault`, so a
typo'd or mis-computed `scene_key` created a brand-new scene that looked exactly
like a registered one. Same family as every other defect in this repo: an
absence silently turned into a plausible-looking record.

**Appearance must never become geometry.** 3DGS / NeRF / generated video describe
how a thing LOOKS. This pipeline is MuJoCo-authoritative -- every physical
verdict comes from a mesh -- and `CONTEXT.md` puts appearance in 视觉域, the axis
that already cost this repo the render gap and 域内后训练. Before this change the
registry had NO channel for an appearance artifact, so the only place a splat
pipeline could put one was `add()`, i.e. the geometry root table.
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import asset_registry as AR

CRASH = (TypeError, AttributeError, IndexError, KeyError, NameError)
W = tempfile.mkdtemp(prefix="ovlap_")


class _Reject:
    def __init__(self, needle): self.needle, self.error = needle, None
    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"expected a rejection mentioning {self.needle!r}; nothing raised")
        if issubclass(et, CRASH):
            raise AssertionError(
                f"the rejection was a CRASH ({et.__name__}: {ev}), not a judgement\n"
                + "".join(traceback.format_exception(et, ev, tb)))
        if not issubclass(et, ValueError):
            return False
        if self.needle not in str(ev):
            raise AssertionError(f"rejected for the wrong reason: want {self.needle!r}, got {ev}")
        self.error = ev
        return True


def rejects(n): return _Reject(n)
def _reg(n): return AR.AssetRegistry(os.path.join(W, n))

FIX = ["counter", "sink", "cabinet"]
POS = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]


# ---------------------------------------------------------------------------
# A: overlays
# ---------------------------------------------------------------------------

def test_overlay_on_an_unregistered_scene_is_refused():
    r = _reg("a1.json")
    sk = AR.scene_key(FIX, POS)
    with rejects("unregistered scene") as e:
        r.add_overlay(sk, language="pick up the mug", seed=0)
    assert not r.overlays, "the refused overlay still created a scene"
    return str(e.error)[:100]


def test_all_libero_plus_perturbation_axes_are_overlays():
    """LIBERO-plus perturbs layout / camera / robot init / language / light /
    background / sensor. All but `layout` are dressings of one scene."""
    r = _reg("a2.json")
    sk = r.register_scene(FIX, POS, source="libero")
    axes = {"camera": "frontview", "robot_init": [0.1] * 7, "language": "拿起杯子",
            "light": "dim", "background": "wood", "sensor": "noisy_depth",
            "task": "pick", "reward": "stage", "seed": 3}
    keys = set()
    for k, v in axes.items():
        keys.add(r.add_overlay(sk, **{k: v}))
    assert len(r.scenes) == 1, f"overlays minted extra scenes: {list(r.scenes)}"
    assert len(r.entries) == 0, "an overlay leaked into the geometry table"
    assert len(keys) == len(axes), f"two different perturbations collided: {len(keys)}"
    return sorted(axes)


def test_layout_is_refused_as_an_overlay_and_told_where_to_go():
    """A layout change alters what scene_key is computed FROM. Recording it as an
    overlay would hide a new scene inside an existing one."""
    with rejects("register a new scene") as e:
        AR.overlay_key("deadbeefdeadbeef", layout="shifted")
    return str(e.error)[:110]


def test_mesh_level_attrs_are_refused_as_overlays():
    for attr, val in (("texture", "red.png"), ("scale", 2.0), ("pose", [0, 0, 0, 1])):
        with rejects("variant"):
            AR.overlay_key("deadbeefdeadbeef", **{attr: val})
    return ["texture", "scale", "pose"]


def test_a_layout_change_really_is_a_different_scene():
    r = _reg("a3.json")
    s1 = r.register_scene(FIX, POS)
    s2 = r.register_scene(FIX, [[0, 0, 0], [1.5, 0, 0], [2, 0, 0]])
    assert s1 != s2, "moving a fixture did not change the scene_key"
    assert len(r.scenes) == 2
    return {"before": s1, "after": s2}


def test_register_scene_is_idempotent():
    r = _reg("a4.json")
    a = r.register_scene(FIX, POS, source="libero")
    b = r.register_scene(FIX, POS, source="libero")
    assert a == b and len(r.scenes) == 1, (a, b, r.scenes)
    return a


def test_overlays_survive_a_disk_round_trip_with_their_scene():
    r = _reg("a5.json")
    sk = r.register_scene(FIX, POS, source="libero")
    r.add_overlay(sk, language="x", seed=1)
    r.save()
    back = AR.AssetRegistry(r.path)
    assert back.scenes == r.scenes and back.overlays == r.overlays
    assert not back.entries, "scene/overlay sections leaked into geometry"
    back.add_overlay(sk, language="y")      # must not raise after reload
    return {"scenes": len(back.scenes), "overlays": len(back.overlays[sk])}


# ---------------------------------------------------------------------------
# C: the appearance layer
# ---------------------------------------------------------------------------

def test_a_splat_cannot_be_registered_as_a_geometry_root():
    r = _reg("c1.json")
    with rejects("APPEARANCE producer") as e:
        r.add("f" * 16, source="gaussian_splat",
              upstream_lineage=["Gaussian Splatting"], license="CC-BY-4.0")
    assert not r.entries, "the refused splat still created a geometry entry"
    return str(e.error)[:110]


def test_an_appearance_key_cannot_enter_the_geometry_table_by_shape():
    """Second, independent barrier: the `app:` NAMESPACE is refused by `add()`.

    ⚠️ The barrier was first written as "every key must be 16 lowercase hex".
    That broke `test_asset_registry`'s fixtures AND contradicted a finding from
    earlier in this same effort (`_looks_like_key` made the identical demand,
    the identical test caught it, and the conclusion was that registry keys were
    never promised to be hashes). The barrier only needs to exclude the
    appearance namespace, so that is all it now does.
    """
    r = _reg("c2.json")
    with rejects("APPEARANCE key"):
        r.add(AR.APPEARANCE_PREFIX + "0123456789abcdef",
              source="ycb", upstream_lineage=["YCB"], license="L")
    return AR.APPEARANCE_PREFIX


def test_appearance_on_an_unknown_base_is_refused():
    r = _reg("c3.json")
    with rejects("unknown base") as e:
        r.add_appearance("a" * 16, "gaussian_splat", source="gsplat")
    assert not r.appearance
    return str(e.error)[:110]


def test_appearance_attaches_to_a_mesh_without_entering_geometry():
    r = _reg("c4.json")
    gh = "b" * 16
    r.add(gh, source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0")
    ak = r.add_appearance(gh, "gaussian_splat", source="gsplat",
                          artifact_sha256="d" * 64)
    assert ak.startswith(AR.APPEARANCE_PREFIX), ak
    assert ak not in r.entries and len(r.entries) == 1, r.entries
    assert list(r.appearances_of(gh)) == [ak]
    r.assert_no_appearance_in_geometry()
    return ak


def test_appearance_can_attach_to_a_scene_too():
    r = _reg("c5.json")
    sk = r.register_scene(FIX, POS)
    ak = r.add_appearance(sk, "generated_video", source="vid2scene")
    assert r.appearance[ak]["base_is_geometry"] is False
    return ak


def test_lineage_never_walks_into_the_appearance_table():
    r = _reg("c6.json")
    gh = "c" * 16
    r.add(gh, source="ycb", upstream_lineage=["YCB"], license="L")
    r.add_appearance(gh, "nerf", source="nerf")
    assert r.lineage_chain(gh) == [gh], r.lineage_chain(gh)
    return r.lineage_chain(gh)


def test_the_invariant_check_catches_a_planted_contamination():
    """The audit that would catch a splat that got in some other way."""
    r = _reg("c7.json")
    r.add("e" * 16, source="ycb", upstream_lineage=["YCB"], license="L")
    r.entries["e" * 16]["source"] = "gsplat"          # plant it directly
    with rejects("GEOMETRY table") as e:
        r.assert_no_appearance_in_geometry()
    return str(e.error)[:110]


def test_appearance_survives_a_disk_round_trip():
    r = _reg("c8.json")
    gh = "1" * 16
    r.add(gh, source="ycb", upstream_lineage=["YCB"], license="L")
    ak = r.add_appearance(gh, "gaussian_splat", source="gsplat")
    r.save()
    back = AR.AssetRegistry(r.path)
    assert list(back.appearance) == [ak] and list(back.entries) == [gh]
    back.assert_no_appearance_in_geometry()
    return {"geometry": len(back.entries), "appearance": len(back.appearance)}


# ---------------------------------------------------------------------------
# mutation proofs
# ---------------------------------------------------------------------------

def mutate_scene_existence_check():
    real = AR.AssetRegistry.add_overlay

    def loose(self, scene, *, source="", **attrs):
        ok = AR.overlay_key(scene, **attrs)
        self.overlays.setdefault(scene, {}).setdefault(ok, {"source": source})
        return ok
    try:
        AR.AssetRegistry.add_overlay = loose
        r = _reg("m1.json")
        r.add_overlay(AR.scene_key(FIX, POS), language="x")
        return len(r.overlays) == 1        # the silent scene is back
    finally:
        AR.AssetRegistry.add_overlay = real


def mutate_appearance_source_guard():
    real = AR.APPEARANCE_SOURCES
    try:
        AR.APPEARANCE_SOURCES = set()
        r = _reg("m2.json")
        r.add("9" * 16, source="gaussian_splat",
              upstream_lineage=["Gaussian Splatting"], license="L")
        return "9" * 16 in r.entries       # the splat is a geometry root again
    finally:
        AR.APPEARANCE_SOURCES = real


def mutate_appearance_base_check():
    """Neutralise the base-existence check; the orphan record must come back.

    ⚠ The first version of this mutation did not mutate ANYTHING -- it simply
    called `add_appearance` with an unknown base and reported whether it was
    refused. It was refused, so the harness reported the mechanism as
    decorative. A mutation proof that does not remove the mechanism tests
    nothing; it is the mirror of the red-that-was-a-crash.
    """
    real = AR.AssetRegistry.add_appearance

    def no_base_check(self, base_key, kind, *, source="", artifact_sha256="", **extra):
        import hashlib as _h, json as _j
        ak = AR.APPEARANCE_PREFIX + _h.sha256(
            _j.dumps([base_key, kind, artifact_sha256], sort_keys=True,
                     default=str).encode()).hexdigest()[:16]
        self.appearance.setdefault(ak, {"base_key": base_key, "kind": kind,
                                        "source": source})
        return ak
    try:
        AR.AssetRegistry.add_appearance = no_base_check
        r = _reg("m3.json")
        ak = r.add_appearance("a" * 16, "nerf", source="nerf")
        return ak in r.appearance        # orphan appearance record exists again
    finally:
        AR.AssetRegistry.add_appearance = real


def main():
    npass = nfail = 0
    print("=" * 76)
    print("RED / GREEN —— overlay 归属 与 外观层隔离")
    print("=" * 76)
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
    for label, fn in (("scene-existence", mutate_scene_existence_check),
                      ("appearance-source-guard", mutate_appearance_source_guard),
                      ("appearance-base-check", mutate_appearance_base_check)):
        try:
            got = fn()
        except Exception as exc:
            got = f"ERROR {type(exc).__name__}: {exc}"
        if got is True:
            print(f"  OK    {label:<24} 去掉判据后缺陷重现")
        else:
            print(f"  ⚠ DECORATION? {label:<24} {got}"); bad += 1
    print(f"\nmutation proof: {bad} mechanism(s) look decorative")
    return 1 if (nfail or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
