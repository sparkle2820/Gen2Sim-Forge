#!/usr/bin/env python3
"""Contract tests for the contracts.

The one that matters most is `test_apply_to_matches_the_hand_rolled_transforms`:
five call sites currently spell the image transform out by hand in two different
forms, and consolidating them is only safe if the single implementation is
provably identical to what they do today. Without that test this module would be
a rewrite wearing a refactor's clothes.

Mutation-verified -- each of these was checked by breaking the implementation:

  drop the `vflip` branch in apply_to    -> apply_to_matches_the_hand_rolled
  let substeps default / allow 1         -> substeps_of_one_is_refused
  make from_json skip re-validation      -> loading_revalidates_embedded_values
  drop the schema_version check          -> schema_version_mismatch_is_refused
  make verify_references warn not raise  -> changed_artifact_is_refused
  have legacy conversion default fields  -> legacy_conversion_invents_nothing
"""
import json
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup, find_module as _find, all_module_files as _all_module_files
_modpath_setup()
from contracts import (  # noqa: E402
    ACTION_BOUNDS_KEYS, ACTION_RUNTIME_KEYS, SCHEMA_VERSION, ActionSpec,
    BuildRecord, CodeProvenance, ImageLayout, ObservationSpec, ReleaseManifest,
    SuccessRewardContract, compose_action_spec, content_hash,
    legacy_manifest_to_build,
)


def _obs():
    return ObservationSpec(
        main_camera="agentview", wrist_camera="robot0_eye_in_hand",
        image=ImageLayout(hflip=True, vflip=False, height=256, width=256),
        proprio_layout=["eef_x", "eef_y", "eef_z", "aa_x", "aa_y", "aa_z",
                        "grip_l", "grip_r"])


def _act(**kw):
    base = dict(n_motion=6, n_gripper=1, action_min=[-1.0] * 6,
                action_max=[1.0] * 6, gripper_convention="threshold_pm1",
                chunk_len=8, control_freq_hz=20.0, substeps=25,
                pre_squash_source="policy_pre_squash")
    base.update(kw)
    return ActionSpec(**base)


def _sr():
    return SuccessRewardContract(success_fn="mujoco._check_success",
                                 reward_terms={"stage": 1.0},
                                 terminal_on_success=True, max_episode_steps=528)


def _release(**kw):
    base = dict(name="r", observation=_obs(), action=_act(),
                success_reward=_sr(), code=CodeProvenance.capture())
    base.update(kw)
    return ReleaseManifest(**base)


# --- the transform consolidation is only safe if it is provably identical ---

def test_apply_to_matches_the_hand_rolled_transforms():
    """The five existing call sites use two forms. Both must be reproduced.

    MJWarp images take hflip only (`[:, ::-1]`); CPU MuJoCo's agentview arrives
    upside down and takes both (`[::-1, ::-1]`). A single global flag would be
    wrong for one of them, which is why the layout is per source.
    """
    img = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)

    mjwarp = ImageLayout(hflip=True, vflip=False, height=4, width=5)
    np.testing.assert_array_equal(mjwarp.apply_to(img), img[:, ::-1])

    cpu = ImageLayout(hflip=True, vflip=True, height=4, width=5)
    np.testing.assert_array_equal(cpu.apply_to(img), img[::-1, ::-1])

    none = ImageLayout(hflip=False, vflip=False, height=4, width=5)
    np.testing.assert_array_equal(none.apply_to(img), img)


def test_apply_to_returns_contiguous_arrays():
    """Negative-stride views are rejected by torch, and that has already cost a
    debugging round elsewhere in this pipeline."""
    img = np.zeros((4, 5, 3), dtype=np.uint8)
    out = ImageLayout(hflip=True, vflip=True, height=4, width=5).apply_to(img)
    assert out.flags["C_CONTIGUOUS"]


# --- the fields tied to known silent failures ------------------------------

def test_substeps_of_one_is_refused():
    """Measured: 14mm of arm authority against a 0.44m reference, 0/16."""
    with pytest.raises(ValueError, match="14mm"):
        _act(substeps=1)


def test_action_bounds_cover_the_motion_dims_only():
    """The gripper is thresholded, not affinely scaled. Sizing the bounds to the
    full action width silently rescales it."""
    with pytest.raises(ValueError, match="MOTION"):
        _act(action_min=[-1.0] * 7, action_max=[1.0] * 7)


def test_pre_squash_source_must_be_one_of_the_two_known_paths():
    with pytest.raises(ValueError, match="pre_squash_source"):
        _act(pre_squash_source="atanh")          # not the recorded spelling


def test_proprio_layout_names_every_dim_and_rejects_duplicates():
    """Storing the number 8 catches a missing dim and is blind to two dims being
    swapped."""
    with pytest.raises(ValueError, match="duplicate"):
        ObservationSpec("a", "b", ImageLayout(True, False, 256, 256),
                        ["x", "x", "y"])
    assert _obs().proprio_dim == 8


def test_mixed_domain_build_must_record_which_episode_is_which():
    with pytest.raises(ValueError, match="episode_domain"):
        BuildRecord(suite="s", tasks=["t"], backend="mjwarp", frame_stride=1,
                    action_source="demo", mixed_domain=True)


# --- write and read go through the same type -------------------------------

def test_round_trip_preserves_every_spec():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json")
        _release().to_json(p)
        back = ReleaseManifest.from_json(p)
        assert back.action.substeps == 25
        assert back.observation.image.hflip and not back.observation.image.vflip
        assert back.observation.proprio_layout == _obs().proprio_layout
        assert back.success_reward.success_fn == "mujoco._check_success"


def test_loading_revalidates_embedded_values():
    """Loading is not parsing.

    A release edited by hand -- or written by an older version whose rules were
    looser -- must be refused at load, not surface later as a number nobody can
    explain.
    """
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json")
        _release().to_json(p)
        doc = json.load(open(p))
        doc["action"]["substeps"] = 1
        json.dump(doc, open(p, "w"))
        with pytest.raises(ValueError, match="14mm"):
            ReleaseManifest.from_json(p)


def test_schema_version_mismatch_is_refused():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json")
        _release().to_json(p)
        doc = json.load(open(p))
        doc["schema_version"] = SCHEMA_VERSION + 1
        json.dump(doc, open(p, "w"))
        with pytest.raises(ValueError, match="schema_version"):
            ReleaseManifest.from_json(p)


# --- references are by content, and are checked ----------------------------

def test_changed_artifact_is_refused():
    """The failure content addressing exists to prevent: a path that still
    resolves after the artifact behind it was replaced, looking entirely normal.
    """
    with tempfile.TemporaryDirectory() as d:
        art = os.path.join(d, "build.parquet")
        open(art, "wb").write(b"original")
        rel = _release(builds={"b0": content_hash(art)})
        rel.verify_references(lambda kind, name: art)          # passes

        open(art, "wb").write(b"replaced")
        with pytest.raises(ValueError, match="changed under the release"):
            rel.verify_references(lambda kind, name: art)


def test_code_provenance_records_both_commit_and_module_hash():
    """Either alone lies: the commit is what a human looks up, the module hash
    is what actually ran, and they disagree whenever the tree is dirty."""
    c = CodeProvenance.capture()
    assert len(c.module_sha256) == 64
    assert isinstance(c.dirty, bool)


# --- migrating the existing manifests --------------------------------------

def test_legacy_conversion_invents_nothing():
    """The old manifests carry twelve of these fields and none of the others.

    Defaulting the missing ones would be the exact mechanism that kept those
    failures silent -- a plausible value standing in for an unrecorded one.
    """
    old = {
        "suite": "libero_goal", "tasks": ["t%d" % i for i in range(10)],
        "renderer": "mjwarp", "frame_stride": 1,
        "action_source": "demonstration HDF5 (unchanged)",
        "render_mae_per_task": {"0": 38.1}, "render_mae_threshold": 20.0,
        "mjwarp_compatibility_mode": "zero_box_mesh_margins",
        "resolution": 256, "mixed_domain": True,
        "episode_domain": {"0": "mjwarp", "1": "cpu"},
        "image_orientation": "policy-facing (mjwarp raw + hflip)",
        "proprio_source": "CPU MuJoCo robosuite convention (unchanged)",
        "renderer_note": "prose", "render_mae_note": "prose",
    }
    b = legacy_manifest_to_build(old)
    assert b.suite == "libero_goal" and len(b.tasks) == 10
    assert b.gate_results == {"0": 38.1}
    assert b.gate_config["render_mae_threshold"] == 20.0
    assert b.backend_config["resolution"] == 256
    assert b.episode_domain == {"0": "mjwarp", "1": "cpu"}
    # the prose fields are NOT silently promoted into structured ones
    assert not hasattr(b, "image_orientation")
    assert "image_orientation" not in b.backend_config


def test_legacy_build_with_no_tasks_is_refused():
    with pytest.raises(ValueError, match="no tasks"):
        legacy_manifest_to_build({"suite": "s", "tasks": []})


if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))


# --- the two halves of the action contract ---------------------------------

RUNTIME_HALF = {"control_freq_hz": 20.0, "substeps": 25, "chunk_len": 8,
                "gripper_convention": "threshold_pm1"}
BOUNDS_HALF = {"min": [-1.0] * 7, "max": [1.0] * 7}


def test_compose_builds_a_complete_spec_from_both_halves():
    spec = compose_action_spec(RUNTIME_HALF, BOUNDS_HALF)
    assert spec.substeps == 25 and spec.control_freq_hz == 20.0
    assert len(spec.action_min) == 6          # motion dims only


def test_compose_names_which_half_is_missing():
    """A missing half must be reported as a missing half. 'Invalid ActionSpec'
    would send the reader to the wrong side of the seam."""
    with pytest.raises(ValueError, match=r"env half missing \['substeps'\]"):
        compose_action_spec({k: v for k, v in RUNTIME_HALF.items()
                             if k != "substeps"}, BOUNDS_HALF)
    with pytest.raises(ValueError, match=r"policy half missing \['max'\]"):
        compose_action_spec(RUNTIME_HALF, {"min": [-1.0] * 7})


def test_compose_refuses_rather_than_defaulting_either_half():
    """Neither side can legitimately supply the other's fields: the env cannot
    know the bounds, the policy cannot know substeps."""
    with pytest.raises(ValueError, match="may be defaulted"):
        compose_action_spec({}, {})


def test_composed_spec_still_enforces_its_own_rules():
    """Composition is not a bypass -- substeps == 1 must still be refused even
    when it arrives through the env's half."""
    bad = dict(RUNTIME_HALF, substeps=1)
    with pytest.raises(ValueError, match="14mm"):
        compose_action_spec(bad, BOUNDS_HALF)


def test_the_env_produces_exactly_the_keys_compose_consumes():
    """Drift between the two sides of the seam, caught without importing the env
    (it needs LIBERO + a GPU).

    ⚠ This reads source text, so it is weaker than an import: it would miss a
    key built dynamically. It is a backstop -- the real guard is the check
    `MJWarpLiberoEnv.__init__` performs against `ACTION_RUNTIME_KEYS` while the
    env is being built, because a green test whose call site is missing is a
    failure mode this repo has already paid for.
    """
    src = open(_find("mjwarp_libero_env.py")).read()
    block = src[src.index("self.action_runtime = {"):]
    block = block[:block.index("}")]
    for k in ACTION_RUNTIME_KEYS:
        assert f'"{k}"' in block, f"env stopped producing {k!r}"

    # ⚠ The first version of this assertion was `"ACTION_RUNTIME_KEYS" in src`,
    # and deleting the env's entire self-check left it green -- the import line
    # alone satisfied it. The guard-test had the same hole as the thing it
    # guarded. Assert the check's BEHAVIOUR is present, not just the name:
    # the comprehension over the shared list, and a raise when it finds anything.
    assert "for k in ACTION_RUNTIME_KEYS if k not in self.action_runtime" in src, \
        "env no longer compares its half against the shared key list"
    after = src[src.index("if k not in self.action_runtime"):]
    assert "raise RuntimeError" in after[:600], \
        "env computes the missing keys but no longer refuses on them"


def test_release_cannot_be_written_without_a_complete_action_spec():
    """The composition step must be unskippable, not merely documented."""
    with pytest.raises(TypeError):
        ReleaseManifest(name="r", observation=_obs(), success_reward=_sr(),
                        code=CodeProvenance.capture())      # no action=


# --- the gate that stops the 18th hand-rolled transform ---------------------

# Deliberate exceptions, each with the reason it is not a convention violation.
# An allowlist rather than a looser pattern: a pattern loose enough to admit
# these would also admit the next real one.
TRANSFORM_ALLOWLIST = {
    # sweeps ALL four orientations on purpose to identify an unknown convention
    "smoke_mjwarp_dataset.py",
    # this module IS the implementation
    "contracts.py",
}


def test_no_hand_rolled_image_transforms_outside_the_spec():
    """The consolidation only holds if the next one is refused.

    Seventeen sites across eight files spelled this out by hand, in two forms.
    All were audited and all were correct for their source -- nothing was
    rebuilt -- but one of them being wrong once already cost a whole corpus,
    built on mirrored images and looking entirely normal.

    ⚠ Adding `ImageLayout` without this gate would have left the repo with one
    MORE correct implementation and no fewer incorrect ones. The count that
    matters is how many places can get it wrong, not how many get it right.
    """
    import glob
    here = os.path.dirname(os.path.abspath(__file__))
    offenders = []
    for path in sorted(_all_module_files()):
        name = os.path.basename(path)
        if name.startswith("test_") or name in TRANSFORM_ALLOWLIST:
            continue
        for i, line in enumerate(open(path, errors="ignore"), 1):
            code = line.split("#")[0]
            if '"""' in line or "``" in line:      # docstrings describe, not do
                continue
            if "[::-1, ::-1]" in code or "[:, ::-1]" in code:
                offenders.append(f"{name}:{i}: {line.strip()[:70]}")
    assert not offenders, (
        "hand-rolled image transform(s) -- use to_policy_frame_cpu / "
        "to_policy_frame_mjwarp from contracts.py:\n  " + "\n  ".join(offenders))


def test_the_allowlist_entries_still_exist():
    """An allowlist that names a deleted file silently widens the gate."""
    here = os.path.dirname(os.path.abspath(__file__))
    for name in TRANSFORM_ALLOWLIST:
        assert os.path.isfile(_find(name)), \
            f"allowlisted {name} no longer exists -- drop it from the list"


# --- sanitisation damage: shell syntax left inside Python strings -----------

def test_no_shell_variables_inside_python_string_literals():
    """The publication sanitisation pass rewrote real paths to `$VAR`, including
    inside Python string literals -- where nothing expands them.

    It broke five places silently, and silently is the operative word:
    `sys.path.insert(0, "$PROJECT_ROOT/scripts")` inserts a directory that does
    not exist, which is a no-op, so the script keeps working right up until the
    import it was supposed to enable is the one that matters. Worse,
    `convert_hdf5_to_rlds` carried `"${PROJECT_ROOT:-$HOME/openvla-oft}/..."` as
    an argparse DEFAULT: running it without the flag produced a directory
    literally named that.

    Docstrings are exempt -- shell examples belong there.
    """
    import ast
    import glob
    import re
    offenders = []
    pattern = re.compile(r"\$\{?[A-Z_][A-Z0-9_]*")
    here = os.path.dirname(os.path.abspath(__file__))
    for path in sorted(_all_module_files()):
        try:
            tree = ast.parse(open(path, errors="ignore").read())
        except SyntaxError:
            continue
        # A template handed to an expander is correct usage, not a defect --
        # `expand("$PROJECT_ROOT/LIBERO", what=...)` is the fix, not the bug.
        expanded = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                fname = getattr(fn, "id", None) or getattr(fn, "attr", None)
                if fname in ("expand", "expandvars", "expanduser"):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            expanded.add(arg.value)

        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                d = ast.get_docstring(node, clean=False)
                if d:
                    docstrings.add(d)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in docstrings or node.value in expanded:
                    continue
                # Only PATH-shaped strings. Help text and error messages name
                # env vars on purpose ("default: $FLOW_REPO") and expanding
                # those would be wrong -- the first version of this test
                # flagged them and would have pushed someone to "fix" prose.
                looks_like_a_path = "/" in node.value and " " not in node.value
                if looks_like_a_path and pattern.search(node.value):
                    offenders.append(
                        f"{os.path.basename(path)}:{node.lineno}: {node.value[:60]!r}")
    assert not offenders, (
        "shell variable in a Python string literal -- it will not expand:\n  "
        + "\n  ".join(offenders))
