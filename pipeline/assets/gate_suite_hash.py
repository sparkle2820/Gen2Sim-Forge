"""Interpreter-independent semantic hash of the asset gate suite.

``ast.dump`` output changes between Python versions (3.13 omits empty
fields that 3.10 prints), so hashing it made the frozen gate identity depend
on the interpreter.  This module hashes an explicit canonical form instead:
node type name + non-empty fields, with typed scalar leaves.  Standard library
only, so any interpreter can recompute it without the asset dependencies.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys

HASH_SCHEME = "canonical-ast-v1"
SELECTED_ASSIGNMENTS = frozenset({"THRESHOLDS", "GATE_FUNCS"})
_SKIPPED_FIELDS = frozenset({"type_comment", "type_params"})


def canonical(node):
    if isinstance(node, ast.AST):
        fields = {}
        for name, value in ast.iter_fields(node):
            if name in _SKIPPED_FIELDS:
                continue
            if value is None or (isinstance(value, list) and not value):
                continue
            fields[name] = canonical(value)
        return [type(node).__name__, fields]
    if isinstance(node, list):
        return [canonical(x) for x in node]
    if isinstance(node, (bool, int, str)) or node is None:
        return [type(node).__name__, node]
    if isinstance(node, float):
        return ["float", node.hex()]
    if isinstance(node, complex):
        return ["complex", node.real.hex(), node.imag.hex()]
    if isinstance(node, bytes):
        return ["bytes", node.hex()]
    if node is Ellipsis:
        return ["Ellipsis"]
    raise TypeError(f"unsupported AST value {type(node).__name__}")


def encode(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def selected_nodes(source: str, filename: str = "<gates>"):
    tree = ast.parse(source, filename=filename)
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if {t.id for t in targets if isinstance(t, ast.Name)} & SELECTED_ASSIGNMENTS:
                nodes.append(node)
    return nodes


def canonical_ast(source: str, filename: str = "<gates>"):
    return [canonical(n) for n in selected_nodes(source, filename)]


def ast_sha256(source: str, filename: str = "<gates>") -> str:
    return hashlib.sha256(encode(canonical_ast(source, filename))).hexdigest()


def suite_sha256(source: str, extras: dict, filename: str = "<gates>") -> str:
    payload = dict(extras)
    payload["hash_scheme"] = HASH_SCHEME
    payload["ast"] = canonical_ast(source, filename)
    return hashlib.sha256(encode(payload)).hexdigest()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0]
    with open(path, "r", encoding="utf-8") as fh:
        source = fh.read()
    print(json.dumps({"python": sys.version.split()[0], "hash_scheme": HASH_SCHEME,
                      "ast_sha256": ast_sha256(source, path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
