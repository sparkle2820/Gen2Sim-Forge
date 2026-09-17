#!/usr/bin/env python3
"""H0y G6: the gate-suite semantic hash must not depend on the interpreter.

The defect this file guards: the frozen identity was the sha256 of
``ast.dump(...)`` output, and ``ast.dump`` prints differently on 3.10 and 3.13.
A value frozen on one interpreter therefore rejected the *same* gate code on
the other.  These tests pin the canonical form, prove two interpreters agree,
prove the frozen constant matches the live code, and prove old stamps that pin
the same semantics are still accepted.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import asset_gates as AG                          # noqa: E402
import gate_suite_hash                            # noqa: E402
from ingest_contracts import (                    # noqa: E402
    GATE_SUITE_EQUIVALENT_STAMPS,
    GATE_SUITE_SEMANTIC_SHA256,
    GATE_SUITE_SEMANTIC_SHA256_KEY,
    GATE_SUITE_VERSION,
    GATE_SUITE_VERSION_KEY,
    GateResult,
    assert_gate_result_current,
)

SNIPPET = ("def f(a, b=1, *args, c: int = 2, **kw) -> int:\n"
           "    return a\n"
           "class K:\n"
           "    x: float = 1.5\n")
GOLDEN_SNIPPET_DIGEST = "7f621b7d0816cec14149ed870441433da961ca89e616b40ae5356ecdd8b5ea91"
V1_SHA = "6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46"
V2_SHA = "969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79"
ASSET_GATES = HERE / "asset_gates.py"


def _stamp(version, sha):
    """A GateResult whose threshold carries a suite stamp."""
    return GateResult(gate="probe", passed=True, measured={},
                      threshold={GATE_SUITE_VERSION_KEY: version,
                                 GATE_SUITE_SEMANTIC_SHA256_KEY: sha},
                      detail="probe")


def test_golden_snippet_digest():
    digest = hashlib.sha256(gate_suite_hash.encode(
        gate_suite_hash.canonical(ast.parse(SNIPPET)))).hexdigest()
    assert digest == GOLDEN_SNIPPET_DIGEST


def test_comments_and_blank_lines_do_not_change_hash_but_semantics_do():
    source = ASSET_GATES.read_text(encoding="utf-8")
    base = gate_suite_hash.ast_sha256(source)
    assert gate_suite_hash.ast_sha256(source + "\n# a trailing comment\n") == base
    assert gate_suite_hash.ast_sha256(source.replace("\n\n\n", "\n\n")) == base
    commented = source.replace(
        "    source_path = path or __file__",
        "    # which file are we hashing\n    source_path = path or __file__")
    assert commented != source
    assert gate_suite_hash.ast_sha256(commented) == base
    mutated = source.replace('    "max_longest_edge_m": Threshold(\n        0.880,',
                             '    "max_longest_edge_m": Threshold(\n        0.990,')
    assert mutated != source, "threshold literal not found; update this test"
    assert gate_suite_hash.ast_sha256(mutated) != base


def test_frozen_value_matches_live_code():
    assert AG.compute_gate_suite_semantic_sha256() == GATE_SUITE_SEMANTIC_SHA256
    assert GATE_SUITE_VERSION == 3
    assert gate_suite_hash.HASH_SCHEME == "canonical-ast-v1"


def test_equivalent_old_stamps_accepted_bad_ones_refused():
    for version, sha in ((1, V1_SHA), (2, V2_SHA),
                         (GATE_SUITE_VERSION, GATE_SUITE_SEMANTIC_SHA256)):
        assert_gate_result_current(_stamp(version, sha))
    for version, sha in ((2, V1_SHA), (3, V1_SHA), (1, "0" * 64)):
        with pytest.raises(ValueError):
            assert_gate_result_current(_stamp(version, sha))
    assert GATE_SUITE_EQUIVALENT_STAMPS == frozenset({(1, V1_SHA), (2, V2_SHA)})


def test_hash_is_the_same_on_every_available_interpreter():
    interpreters = [p for p in os.environ.get("CWMJ_HASH_PYTHONS", "").split(os.pathsep) if p]
    interpreters.append(sys.executable)
    seen, unique = set(), []
    for path in interpreters:
        real = os.path.realpath(path)
        if real not in seen:
            seen.add(real)
            unique.append(path)
    if len(unique) < 2:
        pytest.skip("set CWMJ_HASH_PYTHONS to at least two interpreters")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    digests = {}
    for path in unique:
        proc = subprocess.run([path, str(HERE / "gate_suite_hash.py"), str(ASSET_GATES)],
                              capture_output=True, text=True, env=env)
        assert proc.returncode == 0, (path, proc.stderr[-500:])
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        digests[path] = payload["ast_sha256"]
    assert len(set(digests.values())) == 1, digests


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
