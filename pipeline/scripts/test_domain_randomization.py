#!/usr/bin/env python3
"""Tests for photometric domain randomisation.

The one that carries the most weight is `default_magnitudes_span_the_measured_gap`.
The module's whole argument is that conventional +/-0.1 ranges are too narrow --
measured, +/-0.1 gives MAE 7.3 against a domain gap of 13.1-38.4. If the defaults
drift back to a conventional range, the docstring becomes decoration.

Mutation-verified:
  shrink the defaults to +/-0.1        -> default_magnitudes_span_the_measured_gap
  share one draw across the batch      -> each_world_gets_its_own_perturbation
  drop the clamp                       -> output_stays_in_range
  make `enabled` default True          -> randomisation_is_opt_in
  allow all-zero while enabled         -> enabled_with_zero_magnitudes_is_refused
  mutate the input in place            -> input_is_not_modified
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from domain_randomization import (  # noqa: E402
    MEASURED_GAP_MAE, PhotometricJitter, from_config,
)

torch = pytest.importorskip("torch")


def _batch(n=8, c=3, h=32, w=32, value=0.43):
    return torch.full((n, c, h, w), value) + torch.rand(n, c, h, w) * 0.1


def _gen(seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# --- the calibration claim -------------------------------------------------

def test_default_magnitudes_span_the_measured_gap():
    """Sized to the measured domain gap, not to convention.

    +/-0.1 brightness measures MAE 7.3 on a real MJWarp frame while the gap is
    13.1-38.4. A default that drifts back into the conventional range would make
    the module's stated reasoning false.
    """
    j = PhotometricJitter(enabled=True)
    img = _batch(n=64, value=109.5 / 255.0)
    out = j.apply(img, generator=_gen())
    mae255 = float((out - img).abs().mean()) * 255.0
    lo, hi = MEASURED_GAP_MAE
    # ⚠ No slack factor. The first version asserted `> lo * 0.5` and a mutation
    # shrinking the defaults to the conventional +/-0.1 sailed through, because
    # +/-0.1 measures ~7 and half of 13.1 is 6.55. Hedging the threshold let
    # through exactly the change this test exists to block.
    assert mae255 >= lo, (
        f"MAE {mae255:.1f} is below the measured gap floor {lo}; the "
        f"randomisation spans less than the difference it exists to cover")


def test_stronger_settings_produce_more_perturbation():
    img = _batch(n=64)
    weak = PhotometricJitter(0.05, 0.05, 0.05, enabled=True)
    strong = PhotometricJitter(0.40, 0.40, 0.30, enabled=True)
    d_weak = float((weak.apply(img, generator=_gen(1)) - img).abs().mean())
    d_strong = float((strong.apply(img, generator=_gen(1)) - img).abs().mean())
    assert d_strong > d_weak * 2


# --- opt-in and refusals ----------------------------------------------------

def test_randomisation_is_opt_in():
    """Defaulting it on would change what every existing run trains on with
    nothing recording that it happened."""
    assert PhotometricJitter().enabled is False
    assert from_config({}).enabled is False
    assert from_config(None).enabled is False


def test_disabled_is_exactly_identity():
    img = _batch()
    out = PhotometricJitter().apply(img, generator=_gen())
    assert out is img or torch.equal(out, img)


def test_enabled_with_zero_magnitudes_is_refused():
    """"On" with nothing to do would let a run record claim randomisation while
    training on untouched images."""
    with pytest.raises(ValueError, match="no-op wearing the name"):
        PhotometricJitter(0.0, 0.0, 0.0, enabled=True)


def test_magnitudes_outside_the_unit_range_are_refused():
    with pytest.raises(ValueError, match="must be in"):
        PhotometricJitter(brightness=1.5)
    with pytest.raises(ValueError, match="must be in"):
        PhotometricJitter(contrast=-0.1)


# --- behaviour --------------------------------------------------------------

def test_each_world_gets_its_own_perturbation():
    """32 parallel worlds exist to give 32 domains per update. One draw shared
    across the batch would give a single domain per step and waste that."""
    # Identical across worlds, but with internal structure: contrast scales
    # around each image's own mean, so on a perfectly flat image it is the
    # identity and the test would fail for a reason that is not a defect.
    base = torch.linspace(0.2, 0.8, 8 * 8).reshape(1, 1, 8, 8)
    img = base.expand(16, 3, 8, 8).contiguous()

    # Each channel is checked ALONE. The first version enabled all three, so a
    # mutation that made brightness batch-wide still passed: the other two were
    # still per-world and kept the variance up.
    for name, j in (("brightness", PhotometricJitter(0.3, 0.0, 0.0, enabled=True)),
                    ("contrast", PhotometricJitter(0.0, 0.3, 0.0, enabled=True)),
                    ("channel_gain", PhotometricJitter(0.0, 0.0, 0.25, enabled=True))):
        out = j.apply(img, generator=_gen())
        spread = float(out.flatten(1).mean(dim=1).std())
        if name == "contrast":
            # contrast around each world's own mean leaves the mean unchanged;
            # look at the spread of per-world std instead
            spread = float(out.flatten(1).std(dim=1).std())
        assert spread > 1e-4, f"{name}: all worlds got the same perturbation"


def test_output_stays_in_range():
    for value in (0.02, 0.5, 0.98):
        img = torch.full((32, 3, 8, 8), value)
        out = PhotometricJitter(enabled=True).apply(img, generator=_gen())
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_input_is_not_modified():
    """The caller may still hash or log the raw render."""
    img = _batch()
    before = img.clone()
    PhotometricJitter(enabled=True).apply(img, generator=_gen())
    assert torch.equal(img, before)


def test_same_seed_gives_the_same_perturbation():
    img = _batch()
    j = PhotometricJitter(enabled=True)
    a = j.apply(img, generator=_gen(7))
    b = j.apply(img, generator=_gen(7))
    assert torch.equal(a, b)


def test_channels_last_is_handled():
    img = torch.rand(8, 16, 16, 3)
    out = PhotometricJitter(enabled=True).apply(img, generator=_gen())
    assert out.shape == img.shape


def test_non_batched_input_is_refused():
    with pytest.raises(ValueError, match="4 dims"):
        PhotometricJitter(enabled=True).apply(torch.rand(3, 8, 8))


# --- the run record ---------------------------------------------------------

def test_describe_carries_the_magnitudes_not_just_a_flag():
    """A randomised run that records only `enabled: true` cannot be compared
    with a later one at different magnitudes."""
    d = PhotometricJitter(enabled=True).describe()
    for k in ("enabled", "brightness", "contrast", "channel_gain"):
        assert k in d
    assert d["calibrated_against_mae"] == list(MEASURED_GAP_MAE)


def test_env_applies_jitter_on_the_way_out():
    """Pinned at the call site: applying it in the policy adapter instead would
    leave the recorded observation and the trained-on observation different."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "rlinf_mjwarp_env.py")).read()
    block = src[src.index("def observe(self)"):]
    block = block[:block.index("return {")]
    assert "_jitter.apply(main" in block and "_jitter.apply(wrist" in block


if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))


def test_settle_steps_is_assigned_not_just_read():
    """`settle()` read `self._settle_steps` and nothing assigned it.

    Shipped that way: every `reset()` raised AttributeError and the first RL
    launch died at step 0 with `'_TaskWorlds' object has no attribute
    '_settle_steps'`. The source file is checked rather than the live object
    because constructing the env needs LIBERO and a GPU.

    ⚠ A `grep` for the name is not enough -- the name was present twice, as
    READS. This asserts an ASSIGNMENT exists.
    """
    import re
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "rlinf_mjwarp_env.py")).read()
    assert re.search(r"self\._settle_steps\s*=", src), (
        "_settle_steps is read but never assigned")
    reads = len(re.findall(r"self\._settle_steps", src))
    assert reads >= 3, "expected the assignment plus the two reads in settle()"


def test_no_attribute_is_read_without_ever_being_assigned():
    """Catches the class of bug that killed the first RL launch.

    A slice-based edit removed `self.controller = WarpOSCAdapter(...)` along
    with the block it was meant to delete. `py_compile` passed, every unit test
    passed, and the failure only appeared at runtime -- twice, one attribute at
    a time (`_settle_steps`, then `controller`).

    Patching each as it surfaces is fix-one-run-again. This asserts the whole
    class is closed: every `self.X` read is either assigned somewhere, a method,
    or a known dynamic exception.
    """
    import ast
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "rlinf_mjwarp_env.py")).read()
    tree = ast.parse(src)
    problems = []
    for cls in [n for n in ast.walk(tree) if isinstance(cls_t := n, ast.ClassDef)]:
        methods = {m.name for m in cls.body if isinstance(m, ast.FunctionDef)}
        assigned, read = set(), set()
        for n in ast.walk(cls):
            if isinstance(n, ast.Assign):
                # Targets can be nested: `self.a, _ = f()` is a Tuple whose
                # elements are the real targets. The first version only looked
                # at top-level Attribute targets and reported `self.specs` --
                # assigned by exactly that pattern -- as missing. A checker that
                # cries wolf gets switched off.
                stack = list(n.targets)
                while stack:
                    t = stack.pop()
                    if isinstance(t, (ast.Tuple, ast.List)):
                        stack.extend(t.elts)
                    elif isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) \
                            and t.value.id == "self":
                        assigned.add(t.attr)
            if isinstance(n, (ast.AugAssign, ast.AnnAssign)) and \
                    isinstance(n.target, ast.Attribute):
                assigned.add(n.target.attr)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) \
                    and n.value.id == "self" and isinstance(n.ctx, ast.Load):
                read.add(n.attr)
        missing = read - assigned - methods - set(dir(object))
        for m in sorted(missing):
            problems.append(f"{cls.name}.{m}")
    assert not problems, (
        "read but never assigned (will raise AttributeError at runtime): "
        + ", ".join(problems))
