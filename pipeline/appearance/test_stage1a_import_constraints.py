#!/usr/bin/env python3
"""Who may declare what an import must preserve.

W6 turned ``stage1a_asset_import`` from a module that knew six assets by name
into one that can import a family: an asset it does not know reads its semantic
constraints from the inventory it arrives with.  That is a widening of trust,
so the edges are pinned here.

The rule these tests encode: a pilot's constraints are frozen in the module and
an inventory may not override them, because the Stage1 A run and the gates
hashed from it have to stay reproducible and an inventory is an input any
caller can rewrite.  Everyone else must declare all four keys -- a batch that
imports an asset without saying what the import must preserve has recorded
nothing a reviewer can check.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

import stage1a_asset_import as imp  # noqa: E402

_FULL = {
    "identity": "a tall thin box",
    "task_relevance": "named by no task; imported for family completeness",
    "must_preserve": ["box proportions"],
    "source": "a test",
}


def test_a_pilot_reads_the_frozen_constraints():
    out = imp.resolve_semantic_constraints("A01", {"id": "A01"})
    assert out == dict(imp.SEMANTIC_CONSTRAINTS["A01"])
    assert out is not imp.SEMANTIC_CONSTRAINTS["A01"], "must be a copy"


def test_an_inventory_may_not_override_a_pilot():
    with pytest.raises(SystemExit) as e:
        imp.resolve_semantic_constraints("A01", {"id": "A01", "semantic_constraints": _FULL})
    assert "frozen" in str(e.value)


def test_an_unknown_id_without_constraints_is_refused():
    with pytest.raises(SystemExit) as e:
        imp.resolve_semantic_constraints("A99", {"id": "A99"})
    msg = str(e.value)
    assert "A99" in msg
    for key in imp.REQUIRED_CONSTRAINT_KEYS:
        assert key in msg, "the message must name what is required"


def test_an_unknown_id_with_partial_constraints_names_what_is_missing():
    partial = {k: v for k, v in _FULL.items() if k != "must_preserve"}
    with pytest.raises(SystemExit) as e:
        imp.resolve_semantic_constraints("A99", {"id": "A99", "semantic_constraints": partial})
    assert "must_preserve" in str(e.value)


def test_an_empty_value_counts_as_missing():
    """A key present but empty says nothing, and saying nothing is the failure
    this gate exists to catch."""
    blank = dict(_FULL, must_preserve=[])
    with pytest.raises(SystemExit) as e:
        imp.resolve_semantic_constraints("A99", {"id": "A99", "semantic_constraints": blank})
    assert "must_preserve" in str(e.value)


def test_an_unknown_id_with_full_constraints_is_accepted():
    out = imp.resolve_semantic_constraints("A99", {"id": "A99", "semantic_constraints": _FULL})
    assert out == _FULL
    assert out is not _FULL, "must be a copy"


def test_a_non_dict_declaration_is_refused():
    with pytest.raises(SystemExit):
        imp.resolve_semantic_constraints("A99", {"id": "A99", "semantic_constraints": "yes"})


def test_every_frozen_pilot_carries_the_required_keys():
    """The module's own entries must satisfy the bar it holds inventories to."""
    for aid, block in imp.SEMANTIC_CONSTRAINTS.items():
        missing = [k for k in imp.REQUIRED_CONSTRAINT_KEYS if not block.get(k)]
        assert not missing, f"{aid} is missing {missing}"
