#!/usr/bin/env python3
"""Pinned (state -> expected outputs) pairs, so a backend can be checked instead
of argued about.

Three things needed this and each was doing without:

  * the Warp upgrade gate replayed a 100-control-step trajectory tool and had to
    discover, the hard way, that the measurement it was adjudicating on has a
    24% repeat noise floor;
  * backend qualification (Newton, Genesis) has nothing to qualify AGAINST --
    "compile/reset, observation, reward, success, render, diff report" needs a
    fixed input and a known answer for each;
  * contract regression can only be checked end-to-end, hours per run.

A fixture is one pinned simulator state plus what each engine is expected to
produce from it. That is all.

## What is stored where, and why it is split

    in the repo      states (qpos/qvel), scalars, image content hashes
    outside          the images themselves

The split is not about size -- 40 tasks x 16 states of PNG is about 0.1 GB. It
is about licence. **Fixture images are renders of LIBERO scenes**, i.e.
derivative works of assets whose licence was never declared (`NOTICE.md` §2.3,
`docs/13` §2.1). Committing them would repeat the exposure that document exists
to record. Numeric state is not a render, so it stays.

## The failure this must not have

A golden fixture built from a broken run makes the breakage the reference, and
every later check then confirms it. That is worse than no fixture: it converts
a bug into a specification.

So `build_fixture_case` refuses a task whose render gap exceeds the corpus
gate's threshold unless the caller acknowledges it explicitly -- the same shape
as `--allow_render_gap`, and for the same reason. Four LIBERO tasks are known to
render at MAE 40-46 (`docs/09`); a fixture over those without acknowledgement
would silently bless them.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

FIXTURE_SCHEMA_VERSION = 1

# Above this, a task's MJWarp render is known to disagree with CPU MuJoCo badly
# enough that pinning it would fossilise the disagreement. Same number as the
# corpus builder's gate, deliberately: two thresholds for one question drift.
MAX_RENDER_MAE = 20.0


def sha256_array(a) -> str:
    """Content hash of an array, over its bytes AND its shape.

    Shape is included because two arrays with the same bytes and different
    shapes are different observations, and a hash that ignored it would call a
    (256,256,3) image equal to a (196608,) vector.
    """
    import numpy as np
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


@dataclass
class EngineOutputs:
    """What one engine produced from a pinned state.

    ⚠️ `success` is deliberately NOT here. `CONTEXT.md` makes CPU MuJoCo's
    `_check_success` the judge, and the pipeline evaluates MJWarp by copying its
    state into MuJoCo and asking the same function -- so at a state pinned into
    both engines the verdict is identical by construction. Recording it per
    engine produced a `success_agrees` field that was always true: a check that
    reads as meaningful and tests nothing.

    At a pinned state, success is a property of the STATE. It lives on
    `FixtureCase`. Per-engine success only becomes meaningful after stepping,
    which a pinned-state fixture does not do.
    """
    reward: float
    proprio: List[float]
    main_image_sha256: str
    wrist_image_sha256: str

    def __post_init__(self):
        for name in ("main_image_sha256", "wrist_image_sha256"):
            v = getattr(self, name)
            if len(v) != 64:
                raise ValueError(f"{name} is not a sha256 digest: {v!r}")


@dataclass
class FixtureCase:
    """One pinned state and the answers.

    `qpos` / `qvel` are the state, stored in full: a fixture that referenced an
    init-state index instead would silently follow LIBERO if its init states
    ever changed, which is the opposite of pinning.
    """
    suite: str
    task_id: int
    init_index: int
    qpos: List[float]
    qvel: List[float]
    engines: Dict[str, EngineOutputs]
    success: bool = False            # the judge's verdict on this state
    render_mae: Optional[float] = None
    render_gap_acknowledged: Optional[str] = None

    def __post_init__(self):
        if not self.qpos:
            raise ValueError("a fixture with no state pins nothing")
        if len(self.engines) < 2:
            raise ValueError(
                f"{self.suite}/{self.task_id}: a fixture with one engine cannot "
                f"be a cross-engine reference -- it is just a recording")
        if (self.render_mae is not None and self.render_mae > MAX_RENDER_MAE
                and not self.render_gap_acknowledged):
            raise ValueError(
                f"{self.suite} task {self.task_id}: render MAE {self.render_mae:.1f} "
                f"exceeds {MAX_RENDER_MAE}. Pinning it would make the render gap "
                f"the reference, and every later check would confirm it. Pass an "
                f"acknowledgement naming why this task is being pinned anyway.")


@dataclass
class FixtureSet:
    name: str
    cases: List[FixtureCase] = field(default_factory=list)
    code: Optional[dict] = None
    image_root: Optional[str] = None
    schema_version: int = FIXTURE_SCHEMA_VERSION

    def to_json(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(asdict(self), fh, indent=2, sort_keys=True)
        os.replace(tmp, path)

    @staticmethod
    def from_json(path: str) -> "FixtureSet":
        d = json.load(open(path))
        if d.get("schema_version") != FIXTURE_SCHEMA_VERSION:
            raise ValueError(
                f"{path}: schema_version {d.get('schema_version')} != "
                f"{FIXTURE_SCHEMA_VERSION}; write a migration rather than guessing")
        cases = []
        for c in d["cases"]:
            engines = {k: EngineOutputs(**v) for k, v in c.pop("engines").items()}
            cases.append(FixtureCase(engines=engines, **c))
        return FixtureSet(name=d["name"], cases=cases, code=d.get("code"),
                          image_root=d.get("image_root"))


def compare_to_fixture(case: FixtureCase, engine: str, observed: EngineOutputs,
                       *, proprio_tol: float = 1e-6) -> List[str]:
    """Differences between a fresh run and the pinned answer, as a list.

    A list rather than a bool: "the backend disagrees" is not actionable, and
    the diff report requirement is specifically for saying WHERE.

    ⚠️ Images are compared by hash, so the answer is only ever "same" or
    "different" -- there is no MAE here. That is deliberate: computing an MAE
    needs both images, and the fixture stores hashes precisely because the
    images cannot be committed. When a hash differs, fetch the image from
    `image_root` and measure there.
    """
    if engine not in case.engines:
        raise KeyError(
            f"{engine!r} is not pinned in this fixture (have {sorted(case.engines)}) "
            f"-- comparing against nothing would report zero differences")
    want = case.engines[engine]
    out = []
    if abs(observed.reward - want.reward) > 1e-9:
        out.append(f"reward: {want.reward:.9g} -> {observed.reward:.9g}")
    if len(observed.proprio) != len(want.proprio):
        out.append(f"proprio length: {len(want.proprio)} -> {len(observed.proprio)}")
    else:
        worst = max((abs(a - b) for a, b in zip(observed.proprio, want.proprio)),
                    default=0.0)
        if worst > proprio_tol:
            out.append(f"proprio: max abs diff {worst:.3g} > {proprio_tol:g}")
    for label, got, exp in (("main image", observed.main_image_sha256, want.main_image_sha256),
                            ("wrist image", observed.wrist_image_sha256, want.wrist_image_sha256)):
        if got != exp:
            out.append(f"{label}: {exp[:12]} -> {got[:12]}")
    return out


def cross_engine_report(case: FixtureCase, a: str, b: str) -> Dict[str, Any]:
    """What two PINNED engines disagree about on this state.

    This is the diff report over the fixture rather than over a live run: it
    answers "do these two engines agree here" without either of them running,
    which is what makes a fixture worth having.
    """
    for name in (a, b):
        if name not in case.engines:
            raise KeyError(f"{name!r} not pinned (have {sorted(case.engines)})")
    ea, eb = case.engines[a], case.engines[b]
    prop = max((abs(x - y) for x, y in zip(ea.proprio, eb.proprio)), default=None)
    return {
        "suite": case.suite, "task_id": case.task_id, "init_index": case.init_index,
        "success": case.success,
        "reward_diff": abs(ea.reward - eb.reward),
        "proprio_max_abs_diff": prop,
        "main_image_identical": ea.main_image_sha256 == eb.main_image_sha256,
        "wrist_image_identical": ea.wrist_image_sha256 == eb.wrist_image_sha256,
        "render_mae": case.render_mae,
    }
