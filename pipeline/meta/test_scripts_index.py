#!/usr/bin/env python3
"""Keeps `INDEX.md` honest.

The index only helps if it cannot go stale. A classification written once and
left behind is worse than none: it looks authoritative while describing a
directory that has moved on -- the same failure mode as a comment describing
intent instead of behaviour, which this repo has hit repeatedly
(`declareEpoch`'s "rebuilt at epoch 0", `route_frame`'s least-squares fit that
was an endpoint difference, `FactorHealth.msg`'s "eigenvalue analysis").

So: adding, deleting or re-roling a module fails this test until the index is
regenerated with `python classify_scripts.py --write`.

Mutation-verified: dropping a row from INDEX.md, adding a module without
regenerating, and leaving a redundant override each turn it red.
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import _modpath  # noqa: E402
_modpath.setup()
from classify_scripts import OVERRIDES, classify, render_index  # noqa: E402

INDEX = os.path.join(HERE, "INDEX.md")

#: True when this is a deployed copy of `pipeline/` rather than the checkout.
#: The GPU box gets `pipeline/` rsynced to `$PIPELINE_ROOT` without the repo
#: around it, so repo-level prose (`README.md`, `results/*/README.md`) is not
#: there -- and three modules that the checkout can see named in a doc look
#: `one-off` from inside the deployment. The index is a property of the
#: checkout; regenerating it on the GPU box would be regenerating it from less
#: evidence.
IS_DEPLOYED_COPY = not os.path.isdir(os.path.join(os.path.dirname(HERE), "..", ".git"))


def test_index_exists():
    assert os.path.isfile(INDEX), "run: python classify_scripts.py --write"


def test_namespace_imports_reach_package_and_child(tmp_path,monkeypatch):
    import classify_scripts
    source=tmp_path/'caller.py'
    source.write_text('from workflow.task_features import describe\nimport workflow.query_observations\n')
    monkeypatch.setattr(classify_scripts._modpath,'all_python_files',lambda:[str(source)])
    imports=classify_scripts._module_imports()
    assert imports['workflow']=={'caller.py'}
    assert imports['task_features']=={'caller.py'}
    assert imports['query_observations']=={'caller.py'}


def test_source_lookup_reaches_namespace_without_flat_imports():
    import _modpath
    assert _modpath.find_module('materialize_rgb.py').endswith(os.path.join('workflow','materialize_rgb.py'))
    assert not any(path.endswith(os.sep+'workflow')for path in _modpath.module_dirs())


@pytest.mark.skipif(IS_DEPLOYED_COPY,
                    reason="deployed copy of pipeline/: repo-level prose is not "
                           "here, so the evidence scan sees strictly less than "
                           "the checkout the index was generated from")
def test_index_matches_the_directory():
    want = render_index(classify())
    got = open(INDEX).read()
    if want != got:
        want_rows = {l for l in want.splitlines() if l.startswith("| `")}
        got_rows = {l for l in got.splitlines() if l.startswith("| `")}
        added = sorted(want_rows - got_rows)
        removed = sorted(got_rows - want_rows)
        pytest.fail(
            "INDEX.md is stale -- run `python classify_scripts.py --write`.\n"
            f"  missing from index ({len(added)}): {added[:5]}\n"
            f"  no longer accurate ({len(removed)}): {removed[:5]}")


def test_no_dead_modules():
    """`dead` means not importable-from and not runnable: nothing can reach it.

    Currently zero -- `sitecustomize.py` reaches it by neither route and is
    carried in `OVERRIDES`. If a new one appears, it is either genuinely
    deletable or the classifier is wrong again -- an earlier version filtered on
    `if __name__ == "__main__"` and called six live scripts dead because they
    execute at module level.
    """
    dead = [n for n, (role, *_) in classify().items() if role == "dead"]
    assert not dead, f"unreachable modules: {dead}"


def test_every_override_is_still_needed():
    """An override that the evidence now agrees with is a stale exception, and
    stale exceptions are how an allowlist quietly widens."""
    import classify_scripts
    real = dict(classify_scripts.OVERRIDES)
    try:
        classify_scripts.OVERRIDES = {}
        without = classify()
    finally:
        classify_scripts.OVERRIDES = real
    redundant = [n for n, (role, why) in real.items()
                 if n in without and without[n][0] == role]
    assert not redundant, (
        f"override no longer needed (evidence agrees): {redundant} -- drop it")


def test_every_override_names_a_module_that_exists():
    """Located through `_modpath`, not `HERE`.

    `os.path.isfile(HERE/name)` was right only while every module shared this
    directory; after the split it would reject any override naming a module
    that lives anywhere else -- which is all of them.
    """
    import _modpath
    for name in OVERRIDES:
        _modpath.find_module(name)  # raises FileNotFoundError naming the file


def test_overrides_carry_a_reason():
    for name, entry in OVERRIDES.items():
        assert len(entry) == 2 and entry[1].strip(), \
            f"override for {name} has no reason -- an unexplained exception is a guess"


if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))


def test_package_initializer_is_reached_through_its_namespace():
    import _modpath
    names = {os.path.relpath(path, os.path.dirname(_modpath.__file__))
             for path in _modpath.all_python_files()}
    assert os.path.join("workflow", "__init__.py") in names
    assert classify()["__init__.py"][0] == "library"
