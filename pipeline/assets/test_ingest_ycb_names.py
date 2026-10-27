#!/usr/bin/env python3
"""A name used inside a function must be reachable from some scope.

On 2026-09-15 the CoACD threshold-ladder refactor moved
`import coacd_solid_metrics as CSM` out of the module header and into
`_run_one_coacd`, while `ingest_one` kept building its REFUSED branch out of
`CSM.MIN_CONTAINMENT_AGREEMENT`.  Every open container takes that branch
(`solid is None` for a bowl or a mug), so `024_bowl` died with
`NameError: name 'CSM' is not defined` and the whole asset was refused
(`ingested 0 / 1;  failures: 1`).

Nothing on the ordinary closed-object path ever evaluates that branch, and the
function-body case is not what `pyflakes`-style import checks look at, so the
only cheap way to catch it before a multi-minute ingest run is to look at the
source statically.  This module does that with `ast`, with no `mujoco` import
and no CoACD run.
"""
from __future__ import annotations

import ast
import builtins
import os
import sys
from pathlib import Path

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import _modpath  # noqa: E402

SOURCE = Path(HERE) / "ingest_ycb.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))

# The card requires at least these three to be covered.
REQUIRED_FUNCTIONS = {"ingest_one", "_run_one_coacd", "main"}

TOP_LEVEL_FUNCTIONS = [
    node for node in TREE.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
]


def _bindings_in(node: ast.AST) -> set[str]:
    """Names bound anywhere at or below `node`, without entering a new module scope.

    Deliberately over-broad: a name bound by a nested helper, a comprehension
    variable, a `lambda` parameter or a function-local `import x as y` all count
    as bound for the enclosing function.  Being over-broad can only hide a
    definition, never invent one, and the defect this guards against is a name
    that is bound nowhere at all.
    """
    bound: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            bound.add(child.id)
        elif isinstance(child, ast.arg):
            bound.add(child.arg)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(child.name)
        elif isinstance(child, ast.alias):
            bound.add((child.asname or child.name).split(".")[0])
        elif isinstance(child, ast.ExceptHandler) and child.name:
            bound.add(child.name)
        elif isinstance(child, (ast.Global, ast.Nonlocal)):
            bound.update(child.names)
        elif isinstance(child, ast.MatchAs) and child.name:
            bound.add(child.name)
        elif isinstance(child, ast.MatchStar) and child.name:
            bound.add(child.name)
        elif isinstance(child, ast.MatchMapping) and child.rest:
            bound.add(child.rest)
    return bound


def _loads_in(node: ast.AST) -> set[str]:
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }


def _module_level_names(tree: ast.Module) -> set[str]:
    """Names a function body may rely on: top-level defs, classes and imports.

    Descends through compound statements (`if`, `try`, `with`) because those are
    still module scope, but never into a function body: a name that only exists
    inside another function's locals is not available here.
    """
    bound: set[str] = set()

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(child.name)
                continue
            if isinstance(child, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                                  ast.GeneratorExp)):
                continue
            if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                bound.add(child.id)
            elif isinstance(child, ast.alias):
                bound.add((child.asname or child.name).split(".")[0])
            elif isinstance(child, ast.ExceptHandler) and child.name:
                bound.add(child.name)
            elif isinstance(child, (ast.Global, ast.Nonlocal)):
                bound.update(child.names)
            visit(child)

    visit(tree)
    return bound


MODULE_NAMES = _module_level_names(TREE)
BUILTIN_NAMES = set(dir(builtins))


def _undefined_names(function: ast.AST) -> list[str]:
    available = _bindings_in(function) | MODULE_NAMES | BUILTIN_NAMES
    return sorted(_loads_in(function) - available)


def test_covers_the_functions_the_card_names():
    """A rename must not silently shrink this test's coverage."""
    present = {node.name for node in TOP_LEVEL_FUNCTIONS}
    assert REQUIRED_FUNCTIONS <= present, sorted(REQUIRED_FUNCTIONS - present)
    assert TOP_LEVEL_FUNCTIONS, f"no top-level functions parsed out of {SOURCE}"


@pytest.mark.parametrize("function", TOP_LEVEL_FUNCTIONS,
                         ids=[node.name for node in TOP_LEVEL_FUNCTIONS])
def test_no_undefined_names(function: ast.FunctionDef):
    """`ingest_one uses undefined name: CSM` is the failure this exists for."""
    undefined = _undefined_names(function)
    assert not undefined, (
        f"{function.name} uses undefined name: {', '.join(undefined)} "
        f"({SOURCE.name}:{function.lineno})"
    )
