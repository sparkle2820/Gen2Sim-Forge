#!/usr/bin/env python3
"""The evaluation must execute the protocol its manifest claims.

Both defects pinned here had the same shape and neither raised anything: the
config declared one protocol, the code ran another, and the result JSON recorded
the declaration.  A wrong number is recoverable; a number labelled with a
protocol it was not produced under poisons every comparison built on it.

* `do_sample` -- RLinf's `setup_sample_params` derives the eval flag from
  `temperature_eval` and never reads `do_sample`.  With `temperature_eval: 1.0`
  every evaluation sampled while its JSON said `"do_sample": false`.
* initial states -- `use_fixed_reset_state_ids` / `use_ordered_reset_state_ids`
  were written into every generated env config and read by nobody, so
  evaluations drew random states while claiming a fixed ordered sweep.  The CPU
  comparator consumes states 0..n-1 in order, so the two sides were never paired
  the way the reports said they were.

Both are tested through pure seams, so no GPU, no Ray and no LIBERO install --
the logic under test is the resolution rule, and mocking it would leave nothing.
"""

from __future__ import annotations

import os
import sys

import pytest

# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)

from _modpath import setup as _modpath_setup; _modpath_setup()
sys.path.insert(0, "/root/openvla-oft/scripts")
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))


# --------------------------------------------------------------------------
# do_sample
# --------------------------------------------------------------------------
def _resolve_eval_sampling():
    """Import the seam, or skip if the training stack is not installed here.

    Text-extracting the function used to work but tied the test to a source
    layout: on the runtime box the scripts live under
    `/root/openvla-oft/scripts`, not next to this file, so the extraction hunted
    for a path that does not exist and every case failed on FileNotFoundError --
    a test that fails for the wrong reason is as useless as one that passes for
    the wrong reason.
    """
    driver = pytest.importorskip("rlinf_suite_frozen_eval")
    return driver.resolve_eval_sampling


RLINF_DERIVED = {
    # exactly what RLinf builds for eval given our config: it ignores do_sample
    # and turns sampling ON because temperature_eval is 1.0
    "do_sample": True,
    "temperature": 1.0,
    "top_k": -1,
    "top_p": 1.0,
}


def test_requesting_deterministic_eval_turns_sampling_off():
    resolve = _resolve_eval_sampling()
    out = resolve(RLINF_DERIVED, False)
    assert out["do_sample"] is False, (
        "RLinf derived do_sample=True from temperature_eval; a deterministic "
        "evaluation must override it, not inherit it"
    )


def test_requesting_sampling_keeps_it_on():
    resolve = _resolve_eval_sampling()
    assert resolve(RLINF_DERIVED, True)["do_sample"] is True


def test_the_callers_dict_is_not_mutated():
    """The worker keeps the original around; silent mutation would hide the fix."""
    resolve = _resolve_eval_sampling()
    original = dict(RLINF_DERIVED)
    resolve(RLINF_DERIVED, False)
    assert RLINF_DERIVED == original


def test_temperature_is_neutralised_when_not_sampling():
    """Leaving temperature_eval > 0 is what made RLinf's derivation flip."""
    resolve = _resolve_eval_sampling()
    assert resolve({"do_sample": True, "temperature": 2.5}, False)["temperature"] == 1.0


# --------------------------------------------------------------------------
# initial-state selection
# --------------------------------------------------------------------------
def _resolve_reset_randomize():
    env_mod = pytest.importorskip("mjwarp_libero_env")
    return env_mod.resolve_reset_randomize


# The generated eval config, as `build_libero_env_config` writes it.
GENERATED_CFG = {
    "use_fixed_reset_state_ids": True,
    "use_ordered_reset_state_ids": True,
}


def test_generated_config_produces_a_fixed_ordered_sweep():
    """This is the regression: `reset()` with no argument used to randomise."""
    resolve = _resolve_reset_randomize()
    assert resolve(GENERATED_CFG, None) is False, (
        "the generated config declares fixed ordered initial states; a bare "
        "reset() must honour that, otherwise the manifest describes a protocol "
        "the run did not execute"
    )


def test_config_without_the_keys_still_randomises():
    """Absent declaration keeps the historical behaviour rather than inventing one."""
    resolve = _resolve_reset_randomize()
    assert resolve({}, None) is True


@pytest.mark.parametrize("explicit", [True, False])
def test_an_explicit_argument_overrides_the_config(explicit):
    """Diagnostics must be able to force either mode regardless of config."""
    resolve = _resolve_reset_randomize()
    assert resolve(GENERATED_CFG, explicit) is explicit


def test_either_key_alone_is_enough_to_pin_the_states():
    resolve = _resolve_reset_randomize()
    assert resolve({"use_fixed_reset_state_ids": True}, None) is False
    assert resolve({"use_ordered_reset_state_ids": True}, None) is False


def test_the_keys_are_actually_present_in_the_generated_config():
    """Guard against the fix being defeated by the keys being renamed away.

    The resolution rule above is only load-bearing while the compiler still emits
    these keys; if they are dropped, every evaluation silently reverts to random
    initial states and nothing fails.
    """
    root = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(root, "compile_global_run.py")).read()
    assert '"use_fixed_reset_state_ids"' in src
    assert '"use_ordered_reset_state_ids"' in src
