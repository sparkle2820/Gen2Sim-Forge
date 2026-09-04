#!/usr/bin/env python3
"""Fast checks for all-asset CoACD command construction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from coacd_all_assets_curve import job_command


def command(experimental: bool) -> list[str]:
    args = SimpleNamespace(
        nice=19,
        asset_python=Path("/env/bin/python"),
        repo_root=Path("/repo"),
        max_convex_hull=20,
        mcts_max_depth=5,
        mcts_nodes=50 if experimental else 40,
        mcts_iterations=1000,
        preprocess_resolution=50,
        resolution=2000,
        max_ch_vertex=64,
        seed=0,
        pca=True,
        real_metric=True,
        allow_experimental_mcts_nodes=experimental,
        repair_numerical_convexity=False,
    )
    return job_command(
        args,
        Path("/input.obj"),
        Path("/output"),
        0.005,
        "0-3",
    )


def main() -> None:
    documented = command(False)
    experimental = command(True)
    assert "--allow-experimental-mcts-nodes" not in documented
    assert "--allow-experimental-mcts-nodes" in experimental
    assert experimental[experimental.index("--mcts-nodes") + 1] == "50"
    assert experimental[experimental.index("--mcts-iterations") + 1] == "1000"
    assert "--real-metric" in documented
    assert "--real-metric" in experimental
    print("CoACD all-assets command PASS")


if __name__ == "__main__":
    main()
