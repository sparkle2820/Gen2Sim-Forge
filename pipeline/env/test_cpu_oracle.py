#!/usr/bin/env python3
"""Contract tests for the CPU oracle adapter.

These do not construct LIBERO environments -- that needs the suite, MuJoCo and a
GL context, and is what the slow end-to-end scripts already exercise. What they
pin is the part that actually drifted: the CONFIGURATION each call site gets,
and the fact that there is now one place producing it.

The drift being pinned, found by diffing the three copies' ASTs:

    diagnose.make_cpu_env  ==  frozen_eval.make_cpu_checker   (names only)
    test.make_cpu_checker  --  missing `ignore_done=True`

The third is behavioural and is preserved on purpose; the test below asserts it
is now passed EXPLICITLY, so it cannot go back to being an accident.
"""
import ast
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup, find_module as _find, all_module_files as _all_module_files
_modpath_setup()
import cpu_oracle  # noqa: E402


def _fn(path, name):
    src = open(_find(path)).read()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return ast.get_source_segment(src, n)
    raise AssertionError(f"{path}: no function {name}")


def test_the_production_default_is_ignore_done_true():
    """Named in one place, so changing it is one edit rather than three."""
    import inspect
    sig = inspect.signature(cpu_oracle.semantic_oracle)
    assert sig.parameters["ignore_done"].default is True


def test_semantic_oracle_does_not_allocate_a_renderer():
    """The judge runs often; it must not pay for a framebuffer. Asserted on the
    source because constructing the env needs LIBERO and a GL context."""
    src = _fn("cpu_oracle.py", "semantic_oracle")
    assert "has_offscreen_renderer=False" in src
    assert "use_camera_obs=False" in src


def test_render_oracle_does_allocate_cameras():
    src = _fn("cpu_oracle.py", "render_oracle")
    assert "camera_heights=resolution" in src and "camera_widths=resolution" in src


def test_the_two_roles_are_different_env_classes():
    """Merging them would make every success check allocate a framebuffer.

    ⚠ Asserted on the imported MODULE, not on the class name. The first version
    checked that the string "OffScreenRenderEnv" appeared, and a mutation that
    aliased `ControlEnv as OffScreenRenderEnv` satisfied it -- the same
    name-presence hole that let two earlier guard tests pass while the thing
    they guarded was gone. A name a mutation can supply is not evidence.
    """
    mods = {}
    for role in ("semantic_oracle", "render_oracle"):
        tree = ast.parse(_fn("cpu_oracle.py", role))
        mods[role] = {(n.module, a.name, a.asname)
                      for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                      for a in n.names}
    assert mods["semantic_oracle"] != mods["render_oracle"], \
        "both roles now import the same env class -- the split is gone"
    assert any(m and "env_wrapper" in m for m, _, _ in mods["semantic_oracle"])
    assert not any(m and "env_wrapper" in m for m, _, _ in mods["render_oracle"]), \
        "render_oracle is importing the non-rendering env class"
    assert not any(asname for _, _, asname in mods["render_oracle"]), \
        "aliasing here hides which class is really being built"


@pytest.mark.parametrize("path,name", [
    ("diagnose_cpu_mjwarp_trajectory.py", "make_cpu_env"),
    ("flow_mjwarp_frozen_eval.py", "make_cpu_checker"),
    ("test_warp_torque_osc_libero.py", "make_cpu_checker"),
])
def test_the_copies_now_delegate_instead_of_reimplementing(path, name):
    """Three near-copies existed; a fourth is how the drift happened."""
    src = _fn(path, name)
    assert "semantic_oracle(" in src, f"{path}:{name} no longer delegates"
    assert "ControlEnv(" not in src, f"{path}:{name} reimplements the adapter"


def test_the_test_oracles_divergence_is_explicit_not_accidental():
    """`test_warp_torque_osc_libero` ran with `ignore_done` False while
    production ran True. Preserved, but it must now be WRITTEN DOWN -- if it
    silently reverts to the default the divergence becomes invisible again."""
    src = _fn("test_warp_torque_osc_libero.py", "make_cpu_checker")
    assert "ignore_done=False" in src, (
        "this call site historically differed from production; it must state "
        "the difference rather than inherit whatever the default happens to be")


def test_check_success_reaches_through_exactly_one_wrapper_level():
    """`_check_success` is private and two levels down. `CONTEXT.md` makes it
    the authority for CPU-strict 成功率, so the name should appear once."""
    src = _fn("cpu_oracle.py", "check_success")
    assert "_check_success" in src
    import glob
    others = []
    for p in sorted(_all_module_files()):
        b = os.path.basename(p)
        if b in ("cpu_oracle.py", "test_cpu_oracle.py"):
            continue
        n = open(p, errors="ignore").read().count("_check_success()")
        if n:
            others.append(f"{b}({n})")
    # Not zero yet -- this records the remaining call sites rather than
    # pretending the consolidation is finished.
    assert len(others) <= 6, f"more direct _check_success callers than before: {others}"


if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))
