"""Pin `load_cpu_dir`'s canonical-filename-only loading.

Found 2026-08-29 while building the post-fix (matrix_damping +
freeze_worlds_on_success + newton_pivot_floor + sweep-cursor-fix) four-suite
table: the old loader globbed every `cpu_eval_*.json` in the directory and
did `cpu[run["suite"]] = run` per match in sorted-filename order. Three
diagnostic one-off runs (`cpu_eval_libero_10_probe.json`, `..._solverCG.json`,
`cpu_eval_t0_only.json` -- scoped to 3, 2, and 1 of libero_10's 10 tasks)
all carry `"suite": "libero_10"`, same as the real 10-task baseline
`cpu_eval_libero_10.json`. Sorted alphabetically, `cpu_eval_t0_only.json`
loads last and silently overwrote the full baseline: the paired comparison
table quietly dropped from 10 libero_10 rows to 1, no error, no warning,
still a plausible-looking (non-empty) table. This is the same "last write
on a shared key silently wins" shape as two bugs CLAUDE.md's Known Traps
already documents (per-task attribution via array position, a config key
nothing reads) -- this test exists so it doesn't reappear a fourth time
via some other script that globs this directory.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)

from _modpath import setup as _modpath_setup; _modpath_setup()
from build_four_suite_table import load_cpu_dir  # noqa: E402


def _write(dir_path: Path, name: str, suite: str, task_ids: list[str]) -> None:
    payload = {
        "suite": suite,
        "per_task": {
            tid: {"successes_528": 5, "episodes": 10, "success_rate_528": 0.5}
            for tid in task_ids
        },
    }
    (dir_path / name).write_text(json.dumps(payload))


def test_full_baseline_survives_alongside_narrower_diagnostic_files(tmp_path):
    """The exact scenario that produced the bug: a full 10-task baseline
    plus three narrower one-off files for the same suite, all present in
    the same directory. The canonical file must win, not whichever sorts
    last alphabetically.
    """
    all_ten = [str(i) for i in range(10)]
    _write(tmp_path, "cpu_eval_libero_10.json", "libero_10", all_ten)
    _write(tmp_path, "cpu_eval_libero_10_probe.json", "libero_10", ["2", "4", "6"])
    _write(tmp_path, "cpu_eval_libero_10_solverCG.json", "libero_10", ["4", "6"])
    _write(tmp_path, "cpu_eval_t0_only.json", "libero_10", ["0"])

    cpu = load_cpu_dir(str(tmp_path))

    assert sorted(cpu["libero_10"]["per_task"].keys()) == all_ten


def test_diagnostic_files_alone_are_never_loaded():
    """A directory with only diagnostic files (no canonical
    `cpu_eval_<suite>.json`) must yield nothing for that suite -- not the
    narrower file standing in for the real baseline."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        dir_path = Path(d)
        _write(dir_path, "cpu_eval_libero_10_probe.json", "libero_10", ["2", "4", "6"])
        cpu = load_cpu_dir(str(dir_path))
        assert "libero_10" not in cpu


def test_loads_all_four_canonical_suites(tmp_path):
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        _write(tmp_path, f"cpu_eval_{suite}.json", suite, ["0"])
    cpu = load_cpu_dir(str(tmp_path))
    assert set(cpu.keys()) == {"libero_spatial", "libero_object", "libero_goal", "libero_10"}


def test_internal_suite_field_mismatch_raises_loudly(tmp_path):
    """A file named `cpu_eval_libero_10.json` whose own `suite` field says
    something else must fail loudly, not silently mis-key the result --
    this is the same discipline as the eval-side plan/env mismatch checks
    (E_EVAL_ENV_PLAN_MISMATCH etc. in rlinf_suite_frozen_eval.py)."""
    (tmp_path / "cpu_eval_libero_10.json").write_text(
        json.dumps({"suite": "libero_goal", "per_task": {}})
    )
    with pytest.raises(RuntimeError, match="E_CPU_SUITE_MISMATCH"):
        load_cpu_dir(str(tmp_path))


def test_missing_cpu_dir_files_are_silently_absent_not_an_error(tmp_path):
    """An empty directory (no suite has run CPU-strict yet) must produce an
    empty dict, not raise -- the table renderer already handles a suite with
    no CPU pairing available (prints "未提供 CPU MuJoCo 对照结果")."""
    assert load_cpu_dir(str(tmp_path)) == {}
