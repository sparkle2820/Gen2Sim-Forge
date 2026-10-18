# Frozen LIBERO asset validation

This capsule evaluates the original assets and a reconstructed six-object D3t condition under the installed official OFT policy loop. The official benchmark supplies success; the trace adds actions, exact goal geometry, and timing. Runtime errors propagate and each condition restores its assets.

Set the input paths in `validation-protocol.json`, place both JSON manifests in a dedicated output directory, and set `PYTHONPATH` to this capsule plus the installed OFT/LIBERO roots. Use the existing OFT environment with `MUJOCO_GL=osmesa`, `PYOPENGL_PLATFORM=osmesa`, and `OMP_NUM_THREADS=1`.

```bash
python frozen_asset_eval.py --protocol /absolute/run/validation-protocol.json --mode prepare
python frozen_asset_eval.py --protocol /absolute/run/validation-protocol.json --mode smoke
python frozen_asset_eval.py --protocol /absolute/run/validation-protocol.json --mode eval
python analyze_panel.py /absolute/run/evaluation/episodes.json /absolute/run/analysis --protocol /absolute/run/validation-protocol.json
```

`prepare` builds isolated copies and freezes actual object files after every declared object has texture replacement, positive collision-rewrite receipts for each XML, valid mass and successful loading. `smoke` checks all task goal mappings and executes two short instrumented development episodes. `eval` uses the frozen 100-episode protocol after smoke acceptance. Each phase records a status file; completion requires its successful process exit and result receipt. The transaction checks original XML, visual mesh, texture, extra collision directories, and restoration by bytes. Compiled MJB snapshots and native physical parameters record the simulator models used.

The paired analysis uses 50 matched initial states in 10 task clusters. The D3t treatment jointly replaces visual mesh, texture and collision; its new frozen identity distinguishes reconstruction from the archived development condition.

Run the CPU contract suite from the repository root with Python and NumPy:

```bash
python -m unittest discover -s pipeline/experiments/frozen_asset_validation -p 'test_*.py' -v
```

The tests use the adjacent `protocol/` source oracles and the repository's real asset-backup module. `protocol/source-identities.json` identifies the captured upstream sources. Optional `LIBERO_SITE_OBJECT_SOURCE` and `LIBERO_BACKUP_MODULE` overrides select explicit alternative sources for compatibility checks. The suite covers transaction restoration, predicate equivalence, strict rollout behavior, build receipts and result admission. GPU dynamics and policy inference use the target-runtime smoke and evaluation modes.

Parent: [experiment entry points](../README.md).
