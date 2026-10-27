# Composable generated-scene workflows

The batch core composes imported user meshes and scenes, bounded procedural assets, collision processing, calibrated video, Gaussian appearance, native MuJoCo checks and LIBERO input consumers through typed artifacts and persistent workspaces.

From the repository root, use `PYTHONPATH=pipeline python -m workflow nodes` to list the 17 core operations, then `PYTHONPATH=pipeline python -m workflow validate workflow.json` or `PYTHONPATH=pipeline python -m workflow run workflow.json --workspace runs/example`.

The camera-observation and collision-proxy extension registries add `render_textured_observations` and `simplify_textured_collision`, for 19 operations in the composed scene-admission entry point. Callers compose those shipped registries as follows:

```python
from workflow.nodes import registry
from workflow.asset_observation_nodes import registry as cameras
from collision_proxy import registry as proxies

operations = {**registry(), **cameras(), **proxies()}
```

The scene packet binds source identity, units, transforms, visual/collision geometry, initial state and task semantics. Model outputs and external scanned assets retain their own source records and evaluation denominators. Scene import and physics diagnostics, Gaussian appearance, training inputs and complete policy episodes carry distinct acceptance records.

Use the existing project environment with Python 3.10, MuJoCo 3.13 and the dependencies required by each selected consumer. Gaussian execution uses CUDA, PyTorch and gsplat; calibrated-video tests consume an existing FFmpeg executable through `GEN2SIM_TEST_FFMPEG`. `PYTHONPATH=pipeline python -m pytest pipeline/workflow` runs the workflow regression suite.

The shared asset contract uses gate-suite v3 and `canonical-ast-v1`, with exact compatible v1/v2 stamp pairs. H1 adapters provide object aliases, structured rejection reasons, collision producer profiles, portable wall-thickness routing and probe-camera framing. The verifier accepts `--nconmax-per-world` and `--njmax-per-world`, records cumulative per-world overflow masks and refuses overflowing simulation runs.
