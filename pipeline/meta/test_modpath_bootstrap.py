#!/usr/bin/env python3
"""每个用 `_modpath` 的文件，都真的找得到 `_modpath`。

这条守护的由来：2026-09-04 的目录拆分把一批模块从 `pipeline/` 下一层挪到了两层
（`legacy/turbovla/` 等），而它们的引导写的是**写死两层**的
`os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`。搬完之后这行落在
`pipeline/legacy/` 上，`import _modpath` 于是失败。

失败的样子很有迷惑性：整棵树跑 pytest 时它混在「本机缺 mujoco/torch」的一堆
collection error 里，通过数一个没少（那些文件本来就因为缺依赖跑不起来），所以
16 个文件的引导坏了整整一次提交都没人看见。**用「通过数没变」来验证一次移动是
不够的**——得单独问「引导本身还成立吗」。

不 import 被测文件（多数需要 GPU/torch），只静态地解出引导算出来的那个路径，
再看 `_modpath.py` 在不在那里。
"""
from __future__ import annotations

import ast
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import _modpath  # noqa: E402

PIPELINE = os.path.dirname(os.path.abspath(_modpath.__file__))


def _bootstrap_targets(path: str) -> list[str]:
    """静态求值文件里所有 `sys.path.insert(0, <expr>)` 的 <expr>。

    只认由 `__file__` 出发、经 `os.path.abspath/dirname/join` 构成的表达式，以及
    「向上走到名为 pipeline 的那层」的 while 循环写法。认不出来的返回空——这个
    测试的职责是抓住写死层数的那一类，不是当一个通用求值器。
    """
    tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
    src = open(path, encoding="utf-8", errors="ignore").read()
    if 'while os.path.basename(_p) != "pipeline"' in src:
        return [PIPELINE]  # 深度无关的写法，按定义正确

    out: list[str] = []

    def ev(node):
        # pathlib bootstraps have the same filesystem contract as os.path.
        # Resolve only explicit path operations; never execute source expressions.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"str", "Path"} and len(node.args) == 1:
                value = ev(node.args[0])
                return path if value == "__file__" else value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "resolve" and not node.args:
                return ev(node.func.value)
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            value = ev(node.value)
            return os.path.dirname(value) if value else None
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
                and node.value.attr == "parents" and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int and node.slice.value >= 0):
            value = ev(node.value.value)
            if value:
                for _ in range(node.slice.value + 1):
                    value = os.path.dirname(value)
            return value
        if isinstance(node, ast.Name) and node.id == "HERE":
            return os.path.dirname(path)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            fn = node.func.attr
            if fn == "abspath" and len(node.args) == 1:
                inner = ev(node.args[0])
                return path if inner == "__file__" else (inner and os.path.abspath(inner))
            if fn == "dirname" and len(node.args) == 1:
                inner = ev(node.args[0])
                return inner and os.path.dirname(inner)
            if fn == "join":
                parts = [ev(a) for a in node.args]
                return None if any(p is None for p in parts) else os.path.join(*parts)
        if isinstance(node, ast.Attribute) and node.attr == "__file__":
            return path
        if isinstance(node, ast.Name) and node.id == "__file__":
            return "__file__"
        return None

    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "insert" and len(n.args) == 2):
            continue
        f = n.func.value
        if not (isinstance(f, ast.Attribute) and f.attr == "path"
                and isinstance(f.value, ast.Name) and f.value.id == "sys"):
            continue
        t = ev(n.args[1])
        if t and t != "__file__":
            out.append(t)
    return out


def _files_using_modpath() -> list[str]:
    """每个 import `_modpath` 的仓库内文件，`_modpath.py` 自己除外。"""
    out = []
    for p in _modpath.all_python_files():
        if os.path.basename(p) == "_modpath.py":
            continue
        if "_modpath" in open(p, encoding="utf-8", errors="ignore").read():
            out.append(p)
    return out


def test_there_are_files_to_check():
    """扫描本身别悄悄扫成空的——这正是它要防的那类失败。"""
    assert len(_files_using_modpath()) > 50


@pytest.mark.parametrize("path", _files_using_modpath(),
                         ids=lambda p: os.path.relpath(p, PIPELINE))
def test_bootstrap_reaches_modpath(path: str):
    targets = _bootstrap_targets(path)
    assert targets, (
        f"{os.path.relpath(path, PIPELINE)} 用了 _modpath，却没有可解析的 "
        f"sys.path 引导。深度无关的写法是：\n"
        f'    _p = os.path.abspath(__file__)\n'
        f'    while os.path.basename(_p) != "pipeline" and _p != "/":\n'
        f'        _p = os.path.dirname(_p)\n'
        f'    sys.path.insert(0, _p)')
    assert any(os.path.isfile(os.path.join(t, "_modpath.py")) for t in targets), (
        f"{os.path.relpath(path, PIPELINE)} 的引导指向 {targets}，那里没有 "
        f"_modpath.py。文件挪了层数，而引导写死了 dirname 的层数。")


def test_pathlib_bootstrap_resolves_only_static_paths(tmp_path):
    sample = tmp_path / "assets" / "launcher.py"
    sample.parent.mkdir()
    sample.write_text('from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n')
    assert _bootstrap_targets(str(sample)) == [str(tmp_path)]
    sample.write_text('from pathlib import Path\nimport sys\nHERE = Path(__file__).resolve().parent\nsys.path.insert(0, str(HERE.parent))\n')
    assert _bootstrap_targets(str(sample)) == [str(tmp_path)]
    sample.write_text('import sys\nsys.path.insert(0, obtain_directory())\n')
    assert _bootstrap_targets(str(sample)) == []
