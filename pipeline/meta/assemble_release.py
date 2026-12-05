#!/usr/bin/env python3
"""Assemble a `ReleaseManifest` from artifacts that already exist.

`contracts.py` defined five types and only two of them had a producer.
`ReleaseManifest`, `SuccessRewardContract` and `compose_action_spec` could all
have been deleted without cost -- the same state `asset_registry.py` sat in for
a week. That pattern replicates: every foundation module wired only halfway
grows the stock of "declared but never reached", which is what `CLAUDE.md` §6b
exists to hunt.

This is the missing producer. It is a tool, not a library: it reads a corpus
root, hashes what it finds, and writes one release.

## What it refuses to do

**Nothing is defaulted, and nothing empty is silent.** A release with no assets
recorded and a release whose assets were not yet collected look identical in
JSON, and the second is a lie of omission. So each section that comes up empty
must be acknowledged with an explicit flag naming why. That is the same shape as
`--allow_render_gap`: the gap is allowed, and the allowance is recorded next to
the data.

Ownership of the action contract is split for real -- the env knows `substeps`
and `control_freq_hz`, the policy knows the de-normalisation bounds -- so both
halves arrive here as inputs and `compose_action_spec` refuses if either is
short. This is the only place that knows both.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from contracts import (  # noqa: E402
    LIBERO_PROPRIO_LAYOUT, CodeProvenance, ImageLayout, ObservationSpec, ReleaseManifest,
    SuccessRewardContract, compose_action_spec, content_hash,
    legacy_manifest_to_build,
)

class _NeedsAssertion(Exception):
    """The artifacts cannot answer; a human can, and must say so on the record."""




def observation_from_builds(build_docs: list) -> ObservationSpec:
    """Recover the observation spec, requiring the builds to agree.

    Two builds in one release that were rendered at different resolutions are
    not one release. Disagreement raises rather than picking the first.
    """
    res = {int(d.get("build_record", {}).get("backend_config", {}).get("resolution")
               or d.get("resolution", 0)) for d in build_docs}
    res.discard(0)
    if len(res) != 1:
        raise ValueError(
            f"builds disagree on resolution ({sorted(res)}) -- these are not one "
            f"release; assemble them separately or rebuild at one resolution")
    r = res.pop()
    embedded = [d["observation_spec"] for d in build_docs if "observation_spec" in d]
    if embedded:
        cams = {(e["main_camera"], e["wrist_camera"]) for e in embedded}
        if len(cams) != 1:
            raise ValueError(f"builds disagree on cameras: {sorted(cams)}")
        main, wrist = cams.pop()
        layouts = {tuple(sorted(e["image"].items())) for e in embedded}
        if len(layouts) != 1:
            raise ValueError("builds disagree on image layout")
        layout = ImageLayout(**embedded[0]["image"])
        proprio = embedded[0]["proprio_layout"]
    else:
        # Pre-contract builds carry none of this. Refusing outright would make
        # this tool unusable on every corpus built so far, and assuming the
        # current convention held would be exactly the guess `image_orientation`
        # (a prose string) made uncheckable. So the caller may ASSERT it, and
        # the assertion is recorded as an assertion.
        raise _NeedsAssertion(
            "these builds predate contracts.py and carry no observation_spec. "
            "Pass --assert_observation_spec with --assertion_reason to state the "
            "convention on their behalf; it is stored as asserted, not measured.")
    return ObservationSpec(main_camera=main, wrist_camera=wrist,
                           image=layout, proprio_layout=list(proprio))


def hash_build_artifacts(root: str, suite: str) -> dict:
    """Content hash per parquet shard of one suite."""
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "data", suite, "*.parquet"))):
        out[f"{suite}/{os.path.basename(p)}"] = content_hash(p)
    if not out:
        raise ValueError(f"{suite}: no parquet under {root}/data/{suite}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_root", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--control_freq_hz", type=float, required=True)
    ap.add_argument("--substeps", type=int, required=True)
    ap.add_argument("--chunk_len", type=int, required=True)
    ap.add_argument("--gripper_convention", default="threshold_pm1")
    ap.add_argument("--action_min", required=True,
                    help="comma-separated, motion dims only (policy-owned)")
    ap.add_argument("--action_max", required=True)
    ap.add_argument("--pre_squash_source", default="policy_pre_squash",
                    choices=["policy_pre_squash", "atanh_fallback"])

    ap.add_argument("--success_fn", default="mujoco._check_success")
    ap.add_argument("--reward_terms", default="{}",
                    help='JSON, e.g. {"stage": 1.0}')
    ap.add_argument("--max_episode_steps", type=int, required=True)
    ap.add_argument("--no_terminal_on_success", action="store_true")

    ap.add_argument("--assets_json", help="geometry_hash -> lineage, from asset_registry")
    ap.add_argument("--no_assets", action="store_true",
                    help="acknowledge that no assets are recorded, and why")
    ap.add_argument("--assert_observation_spec", action="store_true",
                    help="for pre-contract builds: assert the standard convention")
    ap.add_argument("--assertion_reason",
                    help="why the assertion is safe; recorded in the release")
    ap.add_argument("--fixtures_root")
    ap.add_argument("--no_fixtures", action="store_true")
    a = ap.parse_args()

    build_paths = sorted(glob.glob(os.path.join(a.corpus_root, "manifest_*.json")))
    if not build_paths:
        raise SystemExit(f"no manifest_*.json under {a.corpus_root}")
    docs = [json.load(open(p)) for p in build_paths]

    builds = {}
    for p, d in zip(build_paths, docs):
        rec = (d["build_record"] if "build_record" in d
               else legacy_manifest_to_build(d).__dict__)
        suite = rec["suite"] if isinstance(rec, dict) else rec.suite
        builds[f"manifest/{suite}"] = content_hash(p)
        builds.update(hash_build_artifacts(a.corpus_root, suite))

    # Empty is a claim, so it has to be made out loud.
    if not a.assets_json and not a.no_assets:
        raise SystemExit(
            "no --assets_json and no --no_assets: a release with no assets and a "
            "release whose assets were never collected serialise identically. "
            "Say which this is.")
    if not a.fixtures_root and not a.no_fixtures:
        raise SystemExit("no --fixtures_root and no --no_fixtures: same reason.")

    assets = json.load(open(a.assets_json)) if a.assets_json else {}
    fixtures = {}
    if a.fixtures_root:
        for p in sorted(glob.glob(os.path.join(a.fixtures_root, "*"))):
            if os.path.isfile(p):
                fixtures[os.path.basename(p)] = content_hash(p)
        if not fixtures:
            raise SystemExit(f"--fixtures_root {a.fixtures_root} contains no files")

    asserted = None
    try:
        observation = observation_from_builds(docs)
    except _NeedsAssertion as exc:
        if not a.assert_observation_spec:
            raise SystemExit(str(exc))
        if not (a.assertion_reason or "").strip():
            raise SystemExit(
                "--assert_observation_spec requires --assertion_reason: an "
                "unexplained assertion is indistinguishable from a guess, and a "
                "guess about the image convention is what cost a corpus once.")
        res = {int(d.get("resolution", 0)) for d in docs} - {0}
        if len(res) != 1:
            raise SystemExit(f"builds disagree on resolution: {sorted(res)}")
        r = res.pop()
        observation = ObservationSpec(
            main_camera="agentview", wrist_camera="robot0_eye_in_hand",
            image=ImageLayout(hflip=True, vflip=False, height=r, width=r),
            proprio_layout=list(LIBERO_PROPRIO_LAYOUT))
        asserted = a.assertion_reason.strip()

    release = ReleaseManifest(
        name=a.name,
        observation=observation,
        action=compose_action_spec(
            runtime={"control_freq_hz": a.control_freq_hz,
                     "substeps": a.substeps,
                     "chunk_len": a.chunk_len,
                     "gripper_convention": a.gripper_convention},
            bounds={"min": [float(x) for x in a.action_min.split(",")],
                    "max": [float(x) for x in a.action_max.split(",")]},
            pre_squash_source=a.pre_squash_source),
        success_reward=SuccessRewardContract(
            success_fn=a.success_fn,
            reward_terms=json.loads(a.reward_terms),
            terminal_on_success=not a.no_terminal_on_success,
            max_episode_steps=a.max_episode_steps),
        code=CodeProvenance.capture(),
        builds=builds, assets=assets, fixtures=fixtures,
        observation_spec_asserted=asserted,
    )
    release.to_json(a.out)

    # Read it back through the same type. Writing and immediately failing to
    # load is the one failure this catches for free, and it is the failure the
    # "write and read go through the same type" rule exists for.
    ReleaseManifest.from_json(a.out)
    print(f"wrote {a.out}\n  builds   {len(builds)} artifacts"
          f"\n  assets   {len(assets)}{'  (acknowledged empty)' if a.no_assets else ''}"
          f"\n  fixtures {len(fixtures)}{'  (acknowledged empty)' if a.no_fixtures else ''}"
          f"\n  code     {release.code.commit[:8]}"
          f"{' DIRTY' if release.code.dirty else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
