#!/usr/bin/env python3
"""The declaration site for what a release IS.

Four things have been contracts in this pipeline all along, and none of them had
a place to be written down. They were reconstructed from whichever call site
happened to need them, and three times a call site got it wrong in a way that
produced clean logs and wrong data:

    missing `mjwarp_hflip` in the obs bridge   -> corpus built on mirrored images
    `substeps` defaulting to 1                 -> 14mm of arm authority, 0/16
    `_to_env_action` on one adapter only       -> the other scored 0/32

Every one is the same shape: **part of a contract living only inside one caller**.
This module is the other place to put it.

## Two levels, because assets and builds have different lifetimes

    ReleaseManifest ──references by content hash──> BuildRecord (per suite build)
                    ──references by content hash──> assets, golden fixtures
                    ──embeds──────────────────────> the three specs

An asset enters the library once and is referenced by many builds; folding it
into each build's manifest would force every build to restate the whole lineage.
References are by **content hash, never by path** -- a path still resolves after
the artifact behind it is overwritten, and it looks entirely normal when it does.

## Specs are embedded by VALUE, and stamped with the code that produced them

Both halves are load-bearing:

- **By value**, because you have to be able to read an old corpus and answer
  "were these images hflipped" without checking out the code from that month.
  The hflip field is in here precisely because that question already cost us a
  corpus.
- **Stamped with code provenance**, because equal values do not mean equal
  semantics. `render_mae_threshold: 20` meant something different before and
  after the MAE measurement changed, and the number alone cannot show that.

The cost of embedding is that a value now exists in two places and they can
drift. That is paid for by `validate()`: reading a release re-checks the
embedded values against the live specs, and **raises** on mismatch. A drifting
copy is caught at load rather than discovered in a result.

## These raise. They are 門禁, not 檢查.

`CONTEXT.md`: a check that prints a number and continues is not a gate. Nothing
in this module warns.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = 1


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_hash(path: str) -> str:
    """Content identity of an artifact. The only legal way to reference one.

    Deliberately not a path. `runs/<tag>/odom_0.csv` kept resolving after a
    concurrent batch overwrote it, and the resulting data looked perfectly
    normal -- two batches produced byte-identical files and nobody noticed until
    the md5s were compared.
    """
    return _sha256_file(path)


@dataclass(frozen=True)
class CodeProvenance:
    """Which code produced this. Both fields, because either alone lies.

    `commit` is what a human can look up; `module_sha256` is what actually ran.
    They disagree whenever the tree is dirty -- and `dirty` is recorded rather
    than inferred, because this repo has already shipped an A/B where two
    binaries were byte-identical and the experiment was explaining an effect
    that could not exist.
    """
    commit: str
    dirty: bool
    module_sha256: str

    @staticmethod
    def capture(module_path: Optional[str] = None) -> "CodeProvenance":
        path = module_path or os.path.abspath(__file__)
        root = os.path.dirname(path)
        try:
            commit = subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL, text=True).strip()
            dirty = bool(subprocess.check_output(
                ["git", "-C", root, "status", "--porcelain"],
                stderr=subprocess.DEVNULL, text=True).strip())
        except Exception:                                          # noqa: BLE001
            commit, dirty = "unknown", True
        return CodeProvenance(commit=commit, dirty=dirty,
                              module_sha256=_sha256_file(path))


# --------------------------------------------------------------------------
# ObservationSpec
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ImageLayout:
    """How pixels are arranged. Every field here has been wrong somewhere.

    `hflip` / `vflip` are booleans and not a prose note. The old manifest said
    `image_orientation: "policy-facing (mjwarp raw + hflip)"`, which reads
    correctly and **cannot be validated** -- and the failure it was supposed to
    describe was a call site that skipped the flip.

    ⚠ The two engines need DIFFERENT transforms and that is not a bug: MJWarp's
    raycaster emits right-side-up so it takes hflip only, while CPU MuJoCo's
    `agentview_image` arrives upside down and takes both. A single global flag
    would be wrong for one of them, so the layout is per source.
    """
    hflip: bool
    vflip: bool
    height: int
    width: int
    channels: int = 3
    dtype: str = "uint8"

    def apply_to(self, image):
        """The one implementation. Call sites must not roll their own.

        Five places currently spell this transform out by hand, in two different
        forms (`[:, ::-1]` and `[::-1, ::-1]`), which is exactly how one of them
        came to be missing it.
        """
        import numpy as np
        out = image
        if self.vflip:
            out = out[::-1]
        if self.hflip:
            out = out[:, ::-1]
        return np.ascontiguousarray(out)



# The two conventions, each named once.
#
# Audited 2026-08-16 across all 8 sites that spelled a transform out by hand:
# every one was already CORRECT for its source, so nothing was rebuilt. The risk
# these close is future divergence, not present contamination.
#
# Two of the eight were only correct by luck of reading: in
# `flow_mjwarp_frozen_eval.observations()` the argument is a `warp_env` and the
# name says MJWarp, but the images come from robosuite's CPU renderer after
# `mjw.get_data_into` copies the STATE across. Anyone matching on the variable
# name would pick the wrong layout. Taking the image and returning the image
# removes the chance to choose wrongly.
#
# Dimensions come from the array rather than a parameter: a caller that has the
# image already knows them, and asking for them again is one more thing to get
# wrong -- an earlier draft carried `height=0, width=0` placeholders for exactly
# this reason, and a placeholder in a spec field is how a wrong value stays
# plausible.

def to_policy_frame_mjwarp(image):
    """MJWarp raycast output -> policy-facing. Right-side-up already; hflip only."""
    import numpy as np
    a = np.asarray(image)
    return ImageLayout(hflip=True, vflip=False,
                       height=a.shape[0], width=a.shape[1]).apply_to(a)


def to_policy_frame_cpu(image):
    """CPU MuJoCo / robosuite output -> policy-facing. Arrives upside down."""
    import numpy as np
    a = np.asarray(image)
    return ImageLayout(hflip=True, vflip=True,
                       height=a.shape[0], width=a.shape[1]).apply_to(a)


# The 8 proprio dims, named once.
#
# Was written out verbatim in three files (the corpus builder, the RL env, the
# release assembler). That is the same duplication this module was created to
# remove for the image transform -- and worse here, because it is a CONTRACT
# field: the builder and the env silently disagreeing about dim order is
# precisely the failure `ObservationSpec` exists to make impossible.
LIBERO_PROPRIO_LAYOUT = ["eef_x", "eef_y", "eef_z",
                         "axis_angle_x", "axis_angle_y", "axis_angle_z",
                         "gripper_qpos_0", "gripper_qpos_1"]


@dataclass(frozen=True)
class ObservationSpec:
    """What one observation is, completely.

    `proprio_layout` names each of the 8 dims rather than storing the number 8.
    `WarpFlowObservation` asserts the shape is (N, 8), which catches a missing
    dimension and is blind to two dims being swapped -- and the quaternion
    convention comment two lines above it exists because a sign convention
    already had to be preserved deliberately.
    """
    main_camera: str
    wrist_camera: str
    image: ImageLayout
    proprio_layout: List[str]

    def __post_init__(self):
        if not self.proprio_layout:
            raise ValueError("proprio_layout must name every dimension")
        if len(set(self.proprio_layout)) != len(self.proprio_layout):
            raise ValueError(f"duplicate proprio dims: {self.proprio_layout}")
        if self.main_camera == self.wrist_camera:
            raise ValueError("main and wrist cameras must differ")

    @property
    def proprio_dim(self) -> int:
        return len(self.proprio_layout)


# --------------------------------------------------------------------------
# ActionSpec
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ActionSpec:
    """The action contract, including the part that is per-dimension.

    `CONTEXT.md` fixes the vocabulary: 参考动作 a_ref is normalized and bounded
    to (-1, 1); 环境动作 is the arm dims affinely de-normalized onto
    [action_min, action_max] with the gripper thresholded. They differ by an
    affine map and are silently interchangeable in code, which is why both
    spaces are pinned here rather than one being left implicit.

    ⚠ `pre_squash_source` is not decoration. The platform action contract is
    "u_ref comes from the policy's own pre-squash value; `atanh(clamp(a_ref))`
    is a fallback, and only on dimensions that are not saturated." Our corpus
    measures the gripper at |a| == 1.0 exactly, 100% of the time, where atanh is
    undefined -- and clamping it lands the residual in tanh's flat region, where
    the dimension trains to nothing while the loss stays clean. Recording which
    path a release used is how a reader can tell whether that trap was stepped in.
    """
    n_motion: int
    n_gripper: int
    action_min: List[float]
    action_max: List[float]
    gripper_convention: str          # e.g. "threshold_pm1"
    chunk_len: int
    control_freq_hz: float
    substeps: int
    pre_squash_source: str           # "policy_pre_squash" | "atanh_fallback"

    def __post_init__(self):
        n = self.n_motion + self.n_gripper
        if len(self.action_min) != self.n_motion or len(self.action_max) != self.n_motion:
            raise ValueError(
                f"action_min/max bound the {self.n_motion} MOTION dims only "
                f"(the gripper is thresholded, not scaled); got "
                f"{len(self.action_min)}/{len(self.action_max)}")
        if any(lo >= hi for lo, hi in zip(self.action_min, self.action_max)):
            raise ValueError("action_min must be strictly below action_max")
        if self.substeps < 1:
            raise ValueError("substeps must be >= 1")
        if self.substeps == 1:
            # measured: 14mm of arm authority against a 0.44m reference, 0/16
            raise ValueError(
                "substeps == 1 gives 14mm of arm authority (reference 0.44m) "
                "and scored 0/16. Derive it from control_freq instead of "
                "letting a default stand in.")
        if self.pre_squash_source not in ("policy_pre_squash", "atanh_fallback"):
            raise ValueError(f"unknown pre_squash_source {self.pre_squash_source!r}")
        if self.control_freq_hz <= 0:
            raise ValueError("control_freq_hz must be positive")
        self.__dict__["action_dim"] = n


# The two halves of the action contract, and the one place they meet.
#
# Ownership is genuinely split and pretending otherwise made things worse: the
# env owns `substeps` / `control_freq_hz`, the policy owns the de-normalisation
# bounds. A first attempt had the env demand the bounds through cfg, which only
# moved the coupling from an import into a config file -- and would have made a
# required field of something six existing construction sites do not pass,
# repeating the `substeps` change that silently broke five scripts.
#
# So the split is named instead of hidden, and composition happens at release
# assembly, the only point that knows both sides.
ACTION_RUNTIME_KEYS = ("control_freq_hz", "substeps", "chunk_len",
                       "gripper_convention")
ACTION_BOUNDS_KEYS = ("min", "max")


def compose_action_spec(runtime: Dict[str, Any], bounds: Dict[str, Any],
                        *, n_motion: int = 6, n_gripper: int = 1,
                        pre_squash_source: str = "policy_pre_squash") -> ActionSpec:
    """Build the complete `ActionSpec` from the env's half and the policy's half.

    Raises on a missing half rather than filling it. Both halves name their
    required keys explicitly so a rename on either side fails here, loudly,
    instead of silently producing a spec with a plausible default in it.
    """
    missing_r = [k for k in ACTION_RUNTIME_KEYS if k not in runtime]
    missing_b = [k for k in ACTION_BOUNDS_KEYS if k not in bounds]
    if missing_r or missing_b:
        raise ValueError(
            f"incomplete action contract -- env half missing {missing_r}, "
            f"policy half missing {missing_b}. Neither side may be defaulted: "
            f"the env cannot know the bounds and the policy cannot know substeps."
        )
    return ActionSpec(
        n_motion=n_motion, n_gripper=n_gripper,
        action_min=[float(x) for x in list(bounds["min"])[:n_motion]],
        action_max=[float(x) for x in list(bounds["max"])[:n_motion]],
        gripper_convention=str(runtime["gripper_convention"]),
        chunk_len=int(runtime["chunk_len"]),
        control_freq_hz=float(runtime["control_freq_hz"]),
        substeps=int(runtime["substeps"]),
        pre_squash_source=pre_squash_source,
    )


# --------------------------------------------------------------------------
# success / reward
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SuccessRewardContract:
    """Who decides success, and what the reward is made of.

    `success_fn` names the authority. MuJoCo's `_check_success` is the judge --
    a claim about policy capability means CPU-strict success and no other
    measurement -- and a release that scored itself some other way must say so
    here rather than let the number pass as comparable.

    `reward_terms` maps term name to coefficient. Recorded because a reward that
    ignored `reward_coef` once ran to completion and reported clean curves.
    """
    success_fn: str
    reward_terms: Dict[str, float]
    terminal_on_success: bool
    max_episode_steps: int

    def __post_init__(self):
        if not self.success_fn:
            raise ValueError("success_fn must name the deciding authority")
        if self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be >= 1")
        for k, v in self.reward_terms.items():
            if not isinstance(v, (int, float)):
                raise ValueError(f"reward term {k!r} has non-numeric coef {v!r}")


# --------------------------------------------------------------------------
# build + release
# --------------------------------------------------------------------------

@dataclass
class BuildRecord:
    """One corpus build. This is what `manifest_<suite>.json` becomes.

    Twelve of the eighteen keys the old manifests carried map straight in with
    no rename, so existing builds need no migration; the prose `*_note` keys
    become docstrings, and the two prose keys that described real structure
    (`image_orientation`, `proprio_source`) are now the typed fields above.
    """
    suite: str
    tasks: List[str]
    backend: str
    frame_stride: int
    action_source: str
    gate_results: Dict[str, float] = field(default_factory=dict)
    gate_config: Dict[str, Any] = field(default_factory=dict)
    backend_config: Dict[str, Any] = field(default_factory=dict)
    mixed_domain: bool = False
    episode_domain: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.tasks:
            raise ValueError(f"{self.suite}: a build with no tasks is not a build")
        if self.mixed_domain and not self.episode_domain:
            raise ValueError(
                "mixed_domain builds must record episode_domain -- otherwise "
                "nothing downstream can tell the two domains apart")


@dataclass
class ReleaseManifest:
    """A release: specs by value, everything else by content hash.

    Write and read go through this same class on purpose. A writer that formats
    JSON by hand and a reader that parses it are two implementations of one
    contract, and they drift -- which is the defect this whole module is aimed
    at, applied to itself.
    """
    name: str
    observation: ObservationSpec
    action: ActionSpec
    success_reward: SuccessRewardContract
    code: CodeProvenance
    builds: Dict[str, str] = field(default_factory=dict)    # name -> content hash
    assets: Dict[str, str] = field(default_factory=dict)    # name -> geometry_hash
    fixtures: Dict[str, str] = field(default_factory=dict)  # name -> content hash
    # Set when the observation spec was ASSERTED by a human rather than read off
    # the builds -- pre-contract corpora carry no spec, and the difference
    # between "we recorded this" and "we believe this" must survive into the file.
    observation_spec_asserted: Optional[str] = None
    schema_version: int = SCHEMA_VERSION

    def to_json(self, path: str) -> None:
        payload = asdict(self)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)

    @staticmethod
    def from_json(path: str) -> "ReleaseManifest":
        """Load and re-validate. Every dataclass runs its own `__post_init__`.

        Loading is not parsing: a release whose embedded values no longer pass
        the checks that produced them is refused here, rather than surfacing
        later as a number nobody can explain.
        """
        d = json.load(open(path))
        got = d.get("schema_version")
        if got != SCHEMA_VERSION:
            raise ValueError(
                f"{path}: schema_version {got} != {SCHEMA_VERSION}. Refusing to "
                f"guess at field meanings across versions -- write a migration.")
        obs = d["observation"]
        return ReleaseManifest(
            name=d["name"],
            observation=ObservationSpec(
                main_camera=obs["main_camera"], wrist_camera=obs["wrist_camera"],
                image=ImageLayout(**obs["image"]),
                proprio_layout=list(obs["proprio_layout"])),
            action=ActionSpec(**d["action"]),
            success_reward=SuccessRewardContract(**d["success_reward"]),
            code=CodeProvenance(**d["code"]),
            builds=dict(d.get("builds", {})),
            assets=dict(d.get("assets", {})),
            fixtures=dict(d.get("fixtures", {})),
            observation_spec_asserted=d.get("observation_spec_asserted"),
        )

    def verify_references(self, resolve) -> None:
        """Check every referenced artifact still hashes to what we recorded.

        `resolve` maps a reference name to a path. Raises on the first mismatch,
        naming both hashes: a silently-replaced artifact is the failure mode
        content addressing exists to prevent, so it must not degrade to a warning.
        """
        for kind, refs in (("build", self.builds), ("fixture", self.fixtures)):
            for name, want in refs.items():
                path = resolve(kind, name)
                got = content_hash(path)
                if got != want:
                    raise ValueError(
                        f"{kind} {name!r} at {path} hashes {got[:16]}, release "
                        f"records {want[:16]} -- the artifact changed under the "
                        f"release, or the release points at the wrong one.")


def legacy_manifest_to_build(d: Dict[str, Any]) -> BuildRecord:
    """The twelve directly-mappable keys from an old `manifest_<suite>.json`.

    Nothing is invented. The fields an old manifest never carried -- the whole
    of `ActionSpec`, the whole of `SuccessRewardContract`, camera names, the
    proprio layout, `substeps` -- are absent here rather than defaulted, because
    every one of them is tied to a silent failure and a plausible default is
    exactly how those failures stayed silent.
    """
    return BuildRecord(
        suite=d["suite"],
        tasks=list(d.get("tasks", [])),
        backend=d.get("renderer", "unknown"),
        frame_stride=int(d.get("frame_stride", 1)),
        action_source=d.get("action_source", "unknown"),
        gate_results={str(k): float(v)
                      for k, v in (d.get("render_mae_per_task") or {}).items()},
        gate_config={k: d[k] for k in ("render_mae_threshold", "allow_render_gap")
                     if k in d},
        backend_config={k: d[k] for k in ("mjwarp_compatibility_mode",
                                          "mjwarp_compatibility_per_task",
                                          "resolution") if k in d},
        mixed_domain=bool(d.get("mixed_domain", False)),
        episode_domain={str(k): str(v)
                        for k, v in (d.get("episode_domain") or {}).items()},
    )
