# ConvexWarp-MJ

> 📚 **Documentation lives on the `docs` branch**, not here. Start at
> `git show docs:docs/README.md` — it indexes every methodology/finding doc and
> opens with a table of conclusions already known to be superseded. Every
> `docs:...` reference below is a literal `git show` argument.


**Evidence-first infrastructure for training vision-language-action policies in
MuJoCo-Warp while preserving MuJoCo/LIBERO task semantics.**

[![Status](https://img.shields.io/badge/status-research%20preview-orange)](#project-status)
[![Platform](https://img.shields.io/badge/platform-Linux--64-lightgrey)](#getting-started)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.9.0-blue)](https://github.com/google-deepmind/mujoco)
[![MuJoCo--Warp](https://img.shields.io/badge/MuJoCo--Warp-3.13.0-76B900)](https://github.com/google-deepmind/mujoco_warp)
[![RL](https://img.shields.io/badge/online%20RL-RLinf-purple)](https://github.com/RLinf/RLinf)
[![License](https://img.shields.io/badge/license-private-critical)](NOTICE.md)

ConvexWarp-MJ combines GPU-parallel MuJoCo-Warp simulation, TurboVLA residual
PPO training, LIBERO-compatible task semantics, and a provenance-aware asset
pipeline. The project is built around one rule: a result is admitted only when
the code, runtime configuration, and failure modes can be audited together.

> [!IMPORTANT]
> **Training and rollout happen in the MuJoCo-Warp domain.** CPU MuJoCo is the
> compilation, initialization, parity, and final semantic oracle—not a substitute
> training environment. CPU-to-MJWarp policy transfer is used only for diagnosis.

## 当前Gen2Sim2Real交付

[当前生产进度：原生CPU/GPU队列、类型化资产交接、物性来源与匹配批次验收](results/gen2sim2real_s1/production-progress-20261111/README.md)。三CPU槽LP4保持默认，NVIDIA EGL为已实测的可选配置。

[本机完整回合效率：同刻主图复用、7对像素／动作／轨迹等价与本机配对计时](results/gen2sim2real_s1/local-render-reuse-20261102/README.md)。性能对照统一本机；LXC连接／传输／排队归运行日志。

[当前产线研究增量：33核心／36组合操作、三类Hyper3D案例与实测纹理导出效率](results/gen2sim2real_s1/hyper3d-cohort-20261101/README.md)。20完整回合与10个生产阶段阻断分开报告，压缩级别按编码成本与传输体积配置。

[工程基线：32核心／35组合操作、结构化资产／感知动作数据与显式实例物性](results/gen2sim2real_s1/production-v1-20261101/README.md)。场景、任务结果、训练资格和真实迁移保留独立证据范围。

[35页最终论文、56文件科学图源与仿真研究版封存范围](results/gen2sim2real_s1/manuscript-final-20261018/README.md)。当前论文范围的私有仿真研究原型已封存。

[高斯面板末端proprio参考帧合同与修正协议](results/gen2sim2real_s1/proprio-contract-20261018/README.md)。 官方body姿态面板20回合完成、四组各5/5；[离线动作头试点](results/gen2sim2real_s1/offline-head-pilot-20261018/README.md)报告训练链路及开发L1上升的结果。

[阶段归档源码、评测数据、视频与可回放研究包](results/gen2sim2real_s1/closure-20261018/README.md)。正式策略面板与记录动作回放采用独立证据单位。

## Key features

| Area | Capability | Status |
|---|---|---|
| Simulation | Batched MuJoCo-Warp physics, rendering, CUDA Graph capture, and torque OSC | Verified |
| Semantics | GPU reward coverage for all 40 LIBERO tasks, checked against official predicates | Verified |
| Online RL | Frozen TurboVLA backbone, residual actor, twin critic, taskwise fp32 GAE, and explicit optimizer roles | Integrated; global convergence still under evaluation |
| Global training | Registry-compiled, task-balanced RLinf plans with solver identity and fail-closed completion sentinels | Verified contracts |
| Rendering | MuJoCo-compatible light-clamp order for directional-light LIBERO scenes | Verified on affected tasks |
| Assets | Watertight/scale/frame/CoACD/collision/mass/friction/render gates | Verified mechanics |
| Identity | Separate geometry, collision, scene, robot, variant, overlay, and lineage namespaces | Verified mechanics; external catalog coverage is partial |
| Evidence | Immutable manifests, hashes, raw measurements, negative controls, and explicit `ERROR`/`INCOMPLETE` states | Enforced |

## Supported manipulation benchmarks and assets

Following the support-matrix style used by [RLinf](https://github.com/RLinf/RLinf),
this project reports support by **integration level**. Only **End-to-end** means a
benchmark has a concrete MuJoCo-Warp adapter and an executable training or
evaluation path.

| Level | Meaning |
|---|---|
| **End-to-end** | Runnable adapter, task semantics, rollout, and training/evaluation path |
| **Foundation** | Reused runtime, format, robot, controller, or metadata layer; not a standalone benchmark |
| **Intake audit** | Executable importer or bounded audit exists; the full collection is not bundled or admitted |
| **Roadmap** | Source and conversion requirements are documented, but no runnable adapter exists |
| **Blocked** | Access, licensing, provenance, or format prerequisites remain unresolved |

### Manipulation benchmarks

| Benchmark | Role in ConvexWarp-MJ | Current coverage | Level |
|---|---|---|---|
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Canonical task, semantic, and interface baseline | MuJoCo-Warp predicates cover all 40 tasks; evaluation interfaces cover the four LIBERO suites; the current global RLinf plan compiles every registered `libero_10` task | **End-to-end** |
| [robosuite](https://github.com/ARISE-Initiative/robosuite) | MuJoCo task construction, robot, gripper, controller, camera, and XML foundation | Reused through the LIBERO stack; no independent robosuite benchmark adapter or score is claimed | **Foundation** |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | Layout, camera, initialization, language, lighting, background, and sensor perturbations | Overlay metadata only; overlays do not create new geometry roots | **Foundation** |
| [DuoBench](https://github.com/RobotControlStack/duobench) | Dual-arm CAD/source intake experiment | Commit-pinned bounded CPU audit; no MuJoCo-Warp task runtime or training adapter | **Intake audit** |
| [RoboCasa / RoboCasa365](https://github.com/robocasa/robocasa) | Kitchen and household expansion target | Fixture lineage and conversion requirements documented; no runtime adapter | **Roadmap** |
| [VLABench](https://github.com/OpenMOSS/VLABench) | Language-conditioned long-horizon manipulation target | MuJoCo source studied; asset provenance and licensing prevent admission | **Blocked** |
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) | Dual-arm collaboration target | SAPIEN-to-MuJoCo conversion and semantic validation are not implemented | **Roadmap** |
| [RLBench](https://github.com/stepjam/RLBench), PerAct, and PerAct2 | Task lineage and algorithm overlays | Catalog/lineage metadata only; no CoppeliaSim-to-MuJoCo-Warp runtime adapter | **Roadmap** |

### Physical asset sources

| Asset family | Accepted path | What is implemented | Level |
|---|---|---|---|
| LIBERO task assets | robosuite MJCF and meshes | Collision identity audit, compilation, task loading, and eight-gate policy; redistribution is not claimed | **End-to-end baseline** |
| [YCB](https://www.ycbbenchmarks.com/) | OBJ/PLY → CoACD → MJCF | Importer, unified identity ledger, derived-asset lineage, and physical/render gates; upstream collection is not bundled | **Intake audit** |
| [Google Scanned Objects](https://fuel.gazebosim.org/1.0/GoogleResearch/models) | OBJ → CoACD → MJCF | Importer, identity resolution, deduplication, and physical/render gates; upstream collection is not bundled | **Intake audit** |
| DuoBench CAD | Commit-pinned source meshes | Geometry/collision identity and bounded CPU structural checks; dynamic collision, friction, and render admission remain incomplete | **Intake audit** |
| robosuite robots, grippers, and controllers | Native MJCF/Python interfaces | Runtime and format source; intentionally not treated as a reusable object-asset root | **Foundation** |
| RoboCasa fixtures | Native MJCF | Provenance policy and fixture-only recommendation documented; no collection importer | **Roadmap** |
| [PartNet-Mobility](https://sapien.ucsd.edu/browse) | Articulated URDF and convex parts | Contract and conversion research only; access and usage terms require resolution | **Blocked** |
| VLABench and RoboTwin assets | Mixed MuJoCo/SAPIEN sources | Source research only; no admitted physical asset set | **Blocked** |

The machine-readable [OVERLAY](pipeline/catalogs/overlay_sources.json) and
[DATA](pipeline/catalogs/data_sources.json) catalogs track perturbations,
datasets, and lineage. They are deliberately excluded from physical-asset and
runtime support counts. See the benchmark and asset survey (`docs:docs/13-benchmark与资产采集调研.md`)
and capacity plan (`docs:docs/16-资产全集下载与容量规划.md`) for provenance, licensing,
download, and storage constraints.

## Architecture

```mermaid
flowchart LR
    R[Benchmark registry] --> P[Reproducible task plan]
    P --> W[MuJoCo-Warp worlds]
    W --> O[TurboVLA + residual policy]
    O --> C[Torque OSC]
    C --> W
    W --> G[GPU predicates and rewards]
    G --> A[RLinf PPO / taskwise fp32 GAE]
    A --> O

    M[CPU MuJoCo + LIBERO] -. compile / init / parity / final oracle .-> W
    I[Asset identity ledger + eight gates] --> W
```

The interfaces are deliberately asymmetric:

- **MuJoCo-Warp** owns batched rollout, rendering, control, and training-domain reward.
- **CPU MuJoCo/LIBERO** owns MJCF compilation, initial states, semantic parity, and
  final success adjudication.
- **RLinf** owns PPO orchestration; repository-local installers add explicit model,
  environment, optimizer, metric, and task-slot contracts.
- **The asset layer** admits reusable geometry only after identity resolution and
  eight physical/rendering gates. OVERLAY and DATA records never mint geometry roots.

## Performance and evidence snapshot

Recorded reference results—not marketing targets:

| Measurement | Result | Evidence |
|---|---:|---|
| Closed-loop throughput | 983 control world-steps/s at 384 worlds | Coexistence report (`docs:docs/04-mjwarp共存管线-方法与结论.md`) |
| CPU/MJWarp 100-step parity | max qpos `1.00e-05`; max qvel `8.41e-05` | Coexistence report (`docs:docs/04-mjwarp共存管线-方法与结论.md`) |
| TurboVLA reference evaluation | 94.75% across four LIBERO suites | Reproduction gate (`docs:docs/08-turbovla-复现门禁.md`) |
| GPU predicate coverage | 40/40 tasks; zero disagreement in the recorded parity set | Online-RL route (`docs:docs/11-路线转向-在线RL与mjlab.md`) |
| Domain post-training example | MJWarp 50.5% → 94.0% on `libero_spatial` t0 | TurboVLA post-training (`docs:docs/12-域内后训练-TurboVLA.md`) |
| Asset identity audit | 106 LIBERO MJCF inputs; 81 measured; 72 collision families; 25 explicit failures | [Collision audit](pipeline/catalogs/libero_collision_identity_audit.json) |

These measurements come from different experiments and must not be combined into
one synthetic score. See [Project status](#project-status) before interpreting them.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/sparkle2820/ConvexWarp-MJ.git
cd ConvexWarp-MJ
```

### 2. Create the asset-audit environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r pipeline/requirements-assets.txt
```

This environment is sufficient for mesh contracts, CoACD, registry, catalog,
and CPU MuJoCo audits. It is **not** the full TurboVLA/RLinf GPU environment.

### 3. Run the no-download catalog checks

```bash
python pipeline/assets/source_catalog.py \
  pipeline/catalogs/overlay_sources.json \
  pipeline/catalogs/data_sources.json

python pipeline/assets/asset_registry.py \
  --identity-claims pipeline/catalogs/asset_identity_fixtures.json \
  --source-catalog pipeline/catalogs/overlay_sources.json \
  --source-catalog pipeline/catalogs/data_sources.json \
  --identity-ledger /tmp/convexwarp_identity.json \
  --audit-output /tmp/convexwarp_identity_audit.json
```

These commands validate shipped metadata and identity policy. They do not claim
that undownloaded YCB, PartNet, RLBench, RH20T, or other external collections
have passed the physical asset gates.

### 4. Run the regression suites

```bash
python -m pip install pytest

pytest -q \
  pipeline/assets/test_asset_identity.py \
  pipeline/assets/test_ingest_identity_bridge.py \
  pipeline/assets/test_mjcf_collision_identity.py \
  pipeline/assets/test_source_catalog.py

pytest -q pipeline/experiments/test_*.py pipeline/legacy/rlinf/test_*.py
```

GPU tests and full policy checks require the external runtime described below.

## Full GPU runtime

The training lane depends on external checkouts and weights that are intentionally
not vendored here:

- [MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp) `3.13.0`
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [OpenVLA-OFT](https://github.com/moojink/openvla-oft)
- TurboVLA checkpoints, DINOv3, and BERT weights
- [RLinf](https://github.com/RLinf/RLinf)

Read [`pipeline/legacy/README.md`](pipeline/legacy/README.md) first — the RLinf line is retired.
The checked-in launcher is fail-closed: it rejects CPU fallback, missing
MuJoCo-Warp evidence, missing optimizer roles, missing taskwise GAE, early stop,
and runtime errors as distinct verdicts.

```bash
# Run this first on the configured GPU host.
python pipeline/probes/check_pipeline_health.py --physics-only

# Full behaviour check additionally needs the model assets.
python pipeline/probes/check_pipeline_health.py \
  --ckpt /path/to/turbovla.pth \
  --dinov3 /path/to/dinov3 \
  --bert /path/to/bert

# Registry-wide online RL. The script currently contains host-specific defaults;
# configure RLINF_RUN_DIR, EMBODIED_PATH, PYTHONPATH, and weight paths first.
bash pipeline/legacy/rlinf/run_global.sh
```

> [!WARNING]
> MuJoCo versions are part of the evaluation identity. A recorded version change
> moved one LIBERO suite by 74.4 percentage points. Always report MuJoCo,
> MuJoCo-Warp, Warp, checkpoint, task plan, and solver versions with a result.

## Asset ingestion

Every physical asset must pass:

1. watertightness;
2. scale;
3. coordinate frame;
4. CoACD fidelity;
5. collision behaviour;
6. mass and inertia;
7. friction under the active solver regime;
8. CPU/MuJoCo-Warp rendering checks.

Identity resolution happens before the compatibility registry is mutated. YCB
and GSO ingests atomically record object, collision, and CoACD-derived identities;
all derived artifacts retain `derived_from`.

See:

- [`pipeline/catalogs/README.md`](pipeline/catalogs/README.md) — catalogs and identity audit
- `docs/13-benchmark与资产采集调研.md` (`docs:docs/13-benchmark与资产采集调研.md`) — source research
- `docs/14-横向覆盖与几何血缘.md` (`docs:docs/14-横向覆盖与几何血缘.md`) — lineage policy
- `docs/16-资产全集下载与容量规划.md` (`docs:docs/16-资产全集下载与容量规划.md`) — storage/download plan

## Repository layout

```text
ConvexWarp-MJ/
├── pipeline/
│   ├── scripts/          Simulation, policy, asset, audit, and test modules
│   ├── rlinf_run/        Global RLinf plans, installers, launchers, and verdicts
│   ├── catalogs/         OVERLAY/DATA metadata and identity audit artifacts
│   ├── rlds_builder/     MJWarp trajectories → RLDS
│   ├── upstream_patches/ Reproducible OpenVLA-OFT and RLinf patches
│   └── prismatic_patches/
├── assets/               Admitted/generated collision artifacts and manifests
├── results/              Immutable measurements and evidence
├── docs/                 Decisions, experiments, failure analyses, and runbooks
├── CONTEXT.md            Domain vocabulary and architectural decisions
└── NOTICE.md             Upstream licenses and redistribution boundaries
```

[`pipeline/meta/INDEX.md`](pipeline/meta/INDEX.md) is generated from code
evidence and classifies every script as a library, supported tool, one-off
measurement, or dead code. Adding a script without updating that index fails the
repository's index regression test.

## Documentation

| Start here | Purpose |
|---|---|
| Online-RL route (`docs:docs/11-路线转向-在线RL与mjlab.md`) | Current architecture and why training must stay in the MJWarp domain |
| TurboVLA post-training (`docs:docs/12-域内后训练-TurboVLA.md`) | Policy path, paired evaluation, and remaining regressions |
| Platform tools (`docs:docs/15-平台底座工具.md`) | Contracts, adapters, gates, and operational tooling |
| Coexistence method (`docs:docs/04-mjwarp共存管线-方法与结论.md`) | Physics/render/control architecture and measured parity |
| Acceptance criteria (`docs:docs/10-验收门槛的定义.md`) | Why each threshold exists and what it can prove |
| Dataset storage plan (`docs:docs/16-资产全集下载与容量规划.md`) | Sparse download, dedup-first ingest, and capacity estimates |

The repository keeps negative results and superseded experiments. They document
which attractive shortcuts were tested and rejected; they are not recommended
production paths.

## Project status

This is a **private research preview**, not a supported SDK or production release.

Verified:

- GPU simulation/control loop and CPU/MJWarp parity gates;
- all-task LIBERO GPU predicate implementation;
- TurboVLA residual actor/critic integration and explicit critic learning rate;
- fp32 trainable-policy path and taskwise fp32 GAE contracts;
- registry-wide task-plan compilation and fail-closed run verdicts;
- asset identity mechanics, importer bridge, and physical/render gate mechanics.

Not yet established:

- a final success rate for the current registry-wide RLinf training run;
- global convergence across benchmarks beyond the currently registered LIBERO suite;
- real-robot transfer or safety;
- complete ingestion of YCB, PartNet-Mobility, RoboCasa, RoboTwin, RLBench,
  RH20T, or other external catalogs;
- redistribution rights for all LIBERO-derived assets.

`PASS`, `FAIL`, `ERROR`, `INCOMPLETE`, and `BLOCKED` are separate states throughout
the project. Missing output is never interpreted as success.

## Contributing

Changes should include:

- a reproducible command and pinned runtime identity;
- a RED proof or mutation/negative control showing the gate can reject;
- explicit accounting for crashes, missing records, and incomplete work;
- updated documentation and `pipeline/meta/INDEX.md` when interfaces change;
- no upstream assets, credentials, checkpoints, or machine-specific logs.

Before submitting a change, run the smallest relevant test suite plus
`pipeline/meta/test_scripts_index.py`. GPU claims require an actual GPU run;
unit tests alone must be labelled as contract verification.

## License and acknowledgements

This repository remains private and has no selected open-source license. Upstream
projects retain their original licenses, and several asset/data sources impose
additional redistribution or non-commercial restrictions. See [`NOTICE.md`](NOTICE.md)
before sharing artifacts.

ConvexWarp-MJ builds on MuJoCo, MuJoCo-Warp, Warp, LIBERO, robosuite,
OpenVLA-OFT, TurboVLA, RLinf, CoACD, trimesh, and their respective communities.
