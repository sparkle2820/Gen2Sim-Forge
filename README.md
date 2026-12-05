<div align="center">

# Gen2Sim-Forge

**Evidence-First Generative-to-Simulation Asset, 3DGS Appearance, and Physics-Verified Manipulation Pipeline for MuJoCo & MuJoCo-Warp**

[![License: MIT](https://img.shields.io/badge/License-MIT-76B900.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![MuJoCo 3.13](https://img.shields.io/badge/MuJoCo-3.13-0066CC.svg)](https://github.com/google-deepmind/mujoco)
[![MuJoCo-Warp](https://img.shields.io/badge/MuJoCo--Warp-3.13-76B900.svg)](https://github.com/google-deepmind/mujoco_warp)
[![3DGS gsplat](https://img.shields.io/badge/3DGS-gsplat%201.5.3-0E8A78.svg)](https://github.com/nerfstudio-project/gsplat)
[![CoACD 1.0.11](https://img.shields.io/badge/Collision-CoACD%201.0.11-4B5563.svg)](https://github.com/SarahWeiii/CoACD)
[![Release Status](https://img.shields.io/badge/Status-Archived%20Research%20Release-6B7280.svg)](#scope-and-archive-notice)

[Overview](#overview) •
[Architecture](#architecture) •
[Visual Gallery](#visual-gallery) •
[Horizontal Track](#horizontal-corpus-expansion) •
[Benchmarks](#benchmarks-and-diagnostics) •
[Quickstart](#quickstart) •
[Repository Structure](#repository-structure) •
[Citation](#citation)

</div>

<p align="center">
  <img src="assets/figures/hero_pipeline.png" alt="Gen2Sim-Forge End-to-End Pipeline Architecture" width="96%"/>
</p>

> [!NOTE]
> **Archived Research Release** — This repository is the final open-source release of the **Gen2Sim-Forge** (formerly *ConvexWarp-MJ / Gen2Sim2Real*) simulation asset and policy-evaluation infrastructure. Active development has concluded; the codebase is frozen and published under the MIT License for full reproducibility and community reuse.

---

## Overview

Building physics-accurate, visually realistic robotic manipulation scenes from everyday objects remains a primary bottleneck in embodied AI. Off-the-shelf 3D generative models produce meshes with non-watertight shells, broken UV seams, arbitrary scales, and unstable resting bases that silently break contact-rich manipulation policies.

**Gen2Sim-Forge** bridges multi-modal asset generation and closed-loop robotic simulation through a **composable, contract-enforced batch pipeline**:

- **Multi-Generator Asset Intake**: Unified ingestion across **Rodin / Hyper3D**, **Hunyuan3D + HunyuanPaint**, **Seed3D**, **TRELLIS.2**, **VLM-to-Blender / CAD**, and **metric ArUco RGB / RGB-D room scans**.
- **Physics-First Collision & Admission**: Automated pose registration, UV seam preservation, **CoACD** convex hull decomposition, **eight-gate asset admission**, **auto collision routing**, **reference-height scaling**, and **static post-wait stability checks**.
- **Dual-Face 3DGS × MuJoCo Representation**: Decouples differentiable **3D Gaussian Splatting (`gsplat 1.5.3`)** appearance rendering from native **MuJoCo 3.13 / MuJoCo-Warp** contact physics, delivering **32/33** paired closed-loop outcome parity between native and 3DGS-mixed policy observations.
- **Structured SimReady Metadata & Synthetic Labels**: Attaches provenance-tracked physical attribute cards (mass, CoM, inertia, friction, coordinate frames, uncertainty) and exports synchronized dual-camera RGB, 2D/3D bounding boxes, instance masks, metric depth, 6-DoF poses, and 20 Hz pose-feedback action trajectories.
- **Horizontal Multi-Corpus Asset Expansion (`H0` / `H1`)**: Parallel horizontal ingestion track for external open-source object corpora (**YCB**, **Google Scanned Objects**, **DuoBench**), featuring cross-Python **canonical AST v3 gate-suite hashing**, standalone CLI `_modpath` bootstrapping, open-cavity / thin-wall collision diagnostics, CoACD hull-cap Pareto sweeps, and **MuJoCo-Warp** GPU batch qualification (**44 signed YCB assets**).
- **High-Throughput Production Scheduling**: Overlap-scheduled **CPU LP4 preparation + GPU 3DGS fitting**, explicit on-demand observation capture (`-50.2%` to `-64.6%` wall time), persistent policy workers, and main-camera frame reuse.

---

## Architecture

Gen2Sim-Forge executes immutable `JobSpec` graphs over **43 registered composable workflow nodes** (`python gen2sim.py nodes`), organizing asset synthesis into four strictly typed stages:

```mermaid
flowchart LR
    subgraph S1["1. Multi-Modal Intake"]
        I1["Image / Video / Text / CAD"] --> G1["Rodin · Hunyuan · Seed3D\nTRELLIS.2 · VLM-Blender"]
    end

    subgraph S2["2. Physics & SimReady Admission"]
        G1 --> P1["Pose & Scale Fit\n(Reference-Height / Slot)"]
        P1 --> P2["CoACD Auto-Routing\n+ 8-Gate Admission"]
        P2 --> P3["SimReady Attribute Card\n(Provenance & Uncertainty)"]
    end

    subgraph S3["3. Dual-Face Appearance"]
        P2 --> A1["CPU LP4 Multi-View Capture"]
        A1 --> A2["gsplat 3DGS Fitting\n(RGB + Alpha Supervision)"]
        A2 --> A3["Multi-View Room 3DGS\n(Metric ArUco / RGB-D)"]
    end

    subgraph S4["4. SceneBundle & Consumers"]
        P3 --> B1["Relocatable SceneBundle\n(MJCF + CoACD + 3DGS + BDDL)"]
        A3 --> B1
        B1 --> C1["Closed-Loop VLA Eval\n(MuJoCo 3.13 / MJWarp)"]
        B1 --> C2["Synchronized Labels &\n20 Hz Pose-Feedback Trajectories"]
    end
```

### Design Principles

| Layer | Responsibility | Contract Guarantee |
| --- | --- | --- |
| **Physics & Semantics** | CPU MuJoCo 3.13 / LIBERO & MuJoCo-Warp | Authoritative contact dynamics, task predicates, and static settle verification |
| **Appearance** | `gsplat 1.5.3` (CUDA) & optional room splat backend | Differentiable view rendering with strict decoupling from collision geometry |
| **Asset Identity** | Separate geometry, collision, scene, variant, and overlay namespaces | Content-hashed provenance (`derived_from`), zero silent mutation |
| **Execution** | Bounded CPU LP4 prep feeding GPU 3DGS/policy workers | Explicit `PASS / FAIL / ERROR / INCOMPLETE / BLOCKED` verdicts; full failure denominator preserved |

---

## Visual Gallery

### Native MuJoCo vs. 3DGS Mixed Dual-Camera Observations

Paired initial observations captured simultaneously from the static main camera (`agentview`) and wrist camera (`robot0_eye_in_hand`) across four generative backends. Physics state, camera extrinsics, and task predicates remain identical across native and 3DGS-mixed arms.

<p align="center">
  <img src="assets/figures/visual_gallery_native_vs_3dgs.png" alt="Dual-Camera Visual Parity: Native MuJoCo vs. 3DGS Mixed Rendering" width="94%"/>
</p>

---

## Supported Generators, Benchmarks & Assets

Support is reported strictly by **integration level** (following the RLinf / NVIDIA support-matrix convention):

| Category | Component | Verified Capability | Level |
| --- | --- | --- | --- |
| **3D Generators** | **Rodin / Hyper3D** (Volcengine Ark) | Textured GLB intake → CoACD → 3DGS → SceneBundle → LIBERO rollout | **End-to-end** |
| **3D Generators** | **Hunyuan3D + HunyuanPaint** | Shape/texture intake, 10-task paired LIBERO evaluation (`42/50` vs. `44/50` orig.) | **End-to-end** |
| **3D Generators** | **Seed3D** | Watertight (`6/6`) intake, UV audit, closed-loop manipulation (`5/5` tomato, `5/5` milk) | **End-to-end** |
| **3D Generators** | **TRELLIS.2** | Mesh intake, physics-stability failure isolation, `4/5` tomato closed-loop | **End-to-end** |
| **Procedural / VLM** | **DeepSeek-VLM → Blender / CAD** | Bounded parametric planning, 72-frame video → 4,000-splat 3DGS → 520-step rollout | **End-to-end** |
| **Scene Scanning** | **Metric ArUco RGB / RGB-D Room** | Multi-view camera registration (`1.08 cm` pos RMSE, `0.36°` rot RMSE) → static room 3DGS | **End-to-end** |
| **Simulation** | **MuJoCo 3.13 + LIBERO** | Canonical task semantics, 40-task predicate verification, multi-object SceneBundles | **End-to-end** |
| **GPU Simulation** | **MuJoCo-Warp 3.13** | Batched GPU physics (`983 world-steps/s` @ 384 worlds), `1e-5` 100-step CPU parity, 40/40 GPU predicates | **End-to-end** |
| **Asset Corpora** | **YCB / Google Scanned Objects / DuoBench** | Horizontal ingestion importers (`H0`/`H1`), canonical AST v3 eight-gate suite, **44 signed YCB assets** via MJWarp GPU verification (upstream collections not bundled) | **Intake audit** |

---

## Horizontal Corpus Expansion

Alongside the vertical **Gen2Sim2Real** generative asset track, **Gen2Sim-Forge** integrates a dedicated **Horizontal Expansion Track** (led by [@Chenxibenxi](https://github.com/Chenxibenxi)) focused on scaling standardized external object corpora into MuJoCo / MuJoCo-Warp under auditable, reproducible contracts:

| Milestone | Scope | Key Engineering Contributions |
| --- | --- | --- |
| **H0 · Foundation & Gate Determinism** | Contract hardening & standalone CLI portability | • Added interpreter-independent **canonical AST v3 gate-suite hashing** ([`gate_suite_hash.py`](pipeline/assets/gate_suite_hash.py), `GATE_SUITE_VERSION = 3` in [`ingest_contracts.py`](pipeline/assets/ingest_contracts.py)), eliminating Python 3.10 vs. 3.13 `ast.dump` drift.<br>• Fixed zero-`PYTHONPATH` CLI bootstrapping (`_modpath.setup()`) across `source_catalog.py` and `asset_registry.py` with subprocess regression tests ([`test_asset_cli_bootstrap.py`](pipeline/assets/test_asset_cli_bootstrap.py)) and automated `INDEX.md` tracking. |
| **H1 · Multi-Corpus Ingestion & Qualification** | YCB, Google Scanned Objects (GSO) & DuoBench | • Built unified importers ([`ingest_ycb.py`](pipeline/assets/ingest_ycb.py), [`ingest_gso.py`](pipeline/assets/ingest_gso.py), [`ingest_duobench.py`](pipeline/assets/ingest_duobench.py)), parameter-ladder qualification, and identity/deduplication ledgers separating physical roots from overlay/data records.<br>• Identified and instrumented **open-cavity / thin-wall container** failure modes (e.g., YCB `024_bowl` and `025_mug` where winding-number containment drops on open shells), adding surface & thin-wall collision metrics ([`thin_wall_metrics.py`](pipeline/assets/thin_wall_metrics.py), [`coacd_surface_metrics.py`](pipeline/assets/coacd_surface_metrics.py)).<br>• Executed CoACD hull-cap autopilot & Pareto sweeps (`41 assets × 7 thresholds`) and **MuJoCo-Warp** GPU batch verification ([`verify_ycb_mjwarp.py`](pipeline/assets/verify_ycb_mjwarp.py)), qualifying **44 signed YCB assets** (with 11 held for open-cavity/threshold review) under the v3 gate stamp. |

---

## Benchmarks and Diagnostics

Every number in the figures below is programmatically assertion-checked against recorded experiment manifests.

### 1. Closed-Loop Policy Evaluation & Native-vs-3DGS Parity

Across 10 LIBERO manipulation tasks (`n = 50` paired episodes), Hunyuan-rebuilt assets match original benchmark objects (`42/50` vs. `44/50`). Across five shared initial states per object, **Hunyuan3D**, **Seed3D**, and **Hyper3D** closely track original-asset success rates, while **Native MuJoCo vs. 3DGS Mixed** achieves **32/33** paired outcome agreement.

<p align="center">
  <img src="assets/figures/fig_benchmark_overview.png" alt="Closed-Loop Benchmark Overview and Native vs 3DGS Parity" width="98%"/>
</p>

### 2. Pose Registration, Input View Selection & UV Seam Fidelity

Progressive ablations across all 10 LIBERO manipulation tasks (`3 fixed initial states per task`, `n = 30` paired rollouts) show that canonical pose alignment, handle-visible functional input views, and seam-preserving UV V-flipping eliminate the generation gap completely:

| Pipeline Stage | Hunyuan3D / Seed3D Success | Delta vs. Raw | Key Fix |
| --- | :---: | :---: | --- |
| Raw full pipeline (`D3a`) | `19 / 30` | — | Unaligned axes + occluded view + welded UVs |
| + Upright pose & yaw registration (`D3r`) | `24 / 30` | `+5` | Canonical world-upright frame |
| + Handle-visible input view (`D3h`, `az125`) | `27 / 30` | `+8` | Functional grasp geometry preserved |
| + Seam-preserving UV V-flip (`D3t` Hunyuan / `D3s` Seed3D) | **`29 / 30`** | **`+10`** | Matches **`29 / 30`** original-asset baseline |

### 3. Physics-Driven Failure Attribution & Reusable Admission Recipes

Policy failures on generated scenes trace directly to contact geometry and static balance rather than appearance:
- Swapping only the container to a coarse `cap300` basket drops success from `9/10` to `3/10` (`exact p = 0.031`).
- Zero-policy 4-second static settle isolates TRELLIS.2 milk's `0/5` collapse to a narrow base causing an **`82.4°`** spontaneous tip-over (`0.0°` on Original/Hunyuan).
- Adopting **`route_mode: auto`** raises loadable complete scenes from **`5/8 → 8/8`**, and **reference-height scaling** lifts mug task success from **`1/6 → 4/6`**.

<p align="center">
  <img src="assets/figures/fig_physics_diagnostics.png" alt="Physics Failure Attribution and Reusable Admission Recipes" width="98%"/>
</p>

### 4. Production Throughput Ledger & 3DGS Supervision Ablation

Matched local wall-clock benchmarks confirm that **explicit on-demand observation capture** (`-50.2%` to `-64.6%`), **bounded CPU LP4 parallel preparation** (`-35.7%`), **batched 3DGS worker reuse** (`-20.0%`), and **4-thread CPU rendering** (`-19.9%`) yield the highest net throughput — outperforming single-GPU EGL (`+21.5%` slower due to GPU contention with 3DGS fitting). Adding **alpha silhouette supervision** over **multi-elevation camera trajectories** boosts 3DGS foreground IoU from **`0.15–0.28` → `0.83–0.89`** and foreground PSNR to **`26.5 dB`**.

<p align="center">
  <img src="assets/figures/fig_efficiency_and_3dgs.png" alt="Production Pipeline Efficiency Ledger and 3DGS Camera Path Ablation" width="98%"/>
</p>

### Key Reference Metrics Summary

| Metric | Verified Result | Scope |
| --- | --- | --- |
| Registered composable workflow nodes | **43 nodes** | `python gen2sim.py nodes` |
| 10-task LIBERO rebuild parity | **42/50** rebuilt vs. **44/50** original | Frozen OpenVLA-OFT, matched states |
| Native vs. 3DGS observation parity | **32/33** paired outcome agreement | 4 independent evaluation studies |
| 20 Hz pose-feedback supervision vs. open-loop replay | **6/6** vs. **2/6** trajectories | Original, Hunyuan, Seed3D |
| Auto collision routing (`route_mode: auto`) | **8/8** vs. **5/8** loadable scenes | Multi-generator intake batch |
| Reference-height scaling (mug task) | **4/6** vs. **1/6** original-task success | 3 sources × 2 initial states |
| Multi-view ArUco room registration | **1.08 cm** pos RMSE · **0.36°** rot RMSE | 24/24 registered frames |
| MuJoCo-Warp batched throughput & parity | **983 world-steps/s** @ 384 worlds · `1.00e-5` max `qpos` diff | 100-step CPU parity; 40/40 GPU predicates |
| Horizontal YCB corpus qualification (`H1`) | **44 signed / 11 held** under canonical AST v3 gate stamp | `GATE_SUITE_VERSION = 3` (Python 3.10 & 3.13 verified) |
| LIBERO MJCF collision-identity audit | **106 inputs** · 81 measured · 72 collision families | [`libero_collision_identity_audit.json`](pipeline/catalogs/libero_collision_identity_audit.json) |

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/sparkle2820/Gen2Sim-Forge.git
cd Gen2Sim-Forge
```

### 2. Set Up the Core Asset & Workflow Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r pipeline/requirements-assets.txt -r pipeline/requirements-workflow-io.txt
```

For full simulation, 3DGS rendering (`gsplat 1.5.3`), and policy evaluation, install the split runtime dependencies in separate environments to preserve MuJoCo 3.13 physics parity:

- **Physics & Policy runtime**: `pipeline/requirements-main.txt` (PyTorch 2.2 + CUDA 12.1 + MuJoCo 3.13 + robosuite + LIBERO)
- **3DGS Appearance runtime**: `pipeline/requirements-appearance.txt` (PyTorch 2.5.1 + CUDA 12.1 + `gsplat 1.5.3`)

### 3. Inspect Composable Workflow Nodes

```bash
python gen2sim.py nodes
```

### 4. Validate Shipped Catalogs & Run the Regression Suite

```bash
# Validate no-download overlay/data catalogs and identity ledger
PYTHONPATH=pipeline python pipeline/assets/source_catalog.py \
  pipeline/catalogs/overlay_sources.json \
  pipeline/catalogs/data_sources.json

# Run workflow, asset-identity, and script-index regression suites
PYTHONPATH=pipeline pytest -q \
  pipeline/workflow \
  pipeline/meta/test_scripts_index.py \
  pipeline/assets/test_asset_identity.py \
  pipeline/assets/test_ingest_identity_bridge.py \
  pipeline/assets/test_mjcf_collision_identity.py \
  pipeline/assets/test_source_catalog.py
```

### 5. Inspect Schemas & Compile a Portable Job Spec

Example `JobSpec` configurations live under [`examples/gen2sim/`](examples/gen2sim/):

```bash
# Inspect the structured SimReady asset-metadata v1 JSON schema
python gen2sim.py asset-metadata-schema

# Compile a portable submission spec against a deployment profile
python gen2sim.py compile-submission \
  examples/gen2sim/submission.raw_asset.json \
  --deployment examples/gen2sim/deployment.example.json \
  --output /tmp/gen2sim_compiled
```

> [!TIP]
> **MuJoCo Version Pinning**: MuJoCo minor versions directly affect contact solver trajectories and LIBERO benchmark scores. Always record exact `mujoco`, `mujoco_warp`, `coacd`, `gsplat`, and policy checkpoint versions alongside any reported metric.

---

## Repository Structure

```text
Gen2Sim-Forge/
├── gen2sim.py                      # Unified CLI entry point for workflow nodes & batch jobs
├── assets/
│   └── figures/                    # Publication-grade architecture, visual gallery & benchmark plots
├── examples/
│   └── gen2sim/                    # Portable JobSpec, physics-profile & deployment configuration examples
├── pipeline/
│   ├── workflow/                   # 43-node composable DAG engine, SimReady metadata, annotations & dispatch
│   ├── assets/                     # Identity ledger, 8-gate admission, CoACD rewrite, pose/UV/texture gates
│   ├── appearance/                 # gsplat 3DGS fitting, multi-view camera sampling & mixed observation rendering
│   ├── collision_proxy.py          # Automated convex collision routing (route_mode: auto)
│   ├── env/                        # CPU MuJoCo oracle, MuJoCo-Warp adapters & parity harnesses
│   ├── eval/                       # Paired closed-loop policy evaluation & predicate logging
│   ├── policies/                   # Frozen VLA / OpenVLA-OFT action-chunk inference adapters
│   ├── catalogs/                   # Machine-readable overlay/data lineage catalogs & collision audit
│   ├── rlds_builder/               # Synchronized RGB/depth/mask/action export to RLDS
│   ├── upstream_patches/           # Minimal, reproducible patches for upstream dependencies
│   ├── meta/                       # Auto-checked module index (INDEX.md) & index regression tests
│   └── requirements-*.txt          # Split dependency manifests (assets / workflow-io / main / appearance)
├── LICENSE                         # MIT License
└── NOTICE.md                       # Upstream dependency licenses & redistribution boundaries
```

---

## Scope and Archive Notice

To maintain full scientific transparency, please note the boundaries of this archived release:

- **Simulation-verified, not real-robot-verified**: All closed-loop manipulation metrics are measured in MuJoCo / MuJoCo-Warp simulation. Physical real-robot deployment was not conducted prior to archival.
- **External assets & weights excluded**: Upstream benchmark meshes (LIBERO / YCB / GSO), pretrained VLA weights, and commercial 3D generator outputs are intentionally excluded to respect third-party licensing (see [`NOTICE.md`](NOTICE.md)).
- **Maintenance status**: This repository is published in read-only / archived state with no ongoing feature roadmap.

---

## Citation

If you find **Gen2Sim-Forge** useful in your research, please cite:

```bibtex
@software{gen2sim_forge_2026,
  title        = {Gen2Sim-Forge: Evidence-First Generative-to-Simulation Asset, 3DGS Appearance, and Physics-Verified Manipulation Pipeline for MuJoCo},
  author       = {Gen2Sim-Forge Contributors},
  year         = {2026},
  url          = {https://github.com/sparkle2820/Gen2Sim-Forge},
  license      = {MIT}
}
```

---

## License and Acknowledgements

This repository is released under the [MIT License](LICENSE). Third-party software dependencies retain their original licenses; see [`NOTICE.md`](NOTICE.md) for full details.

**Track Contributors**:
- **Vertical Track (Gen2Sim2Real Generative Pipeline, 3DGS Appearance & Closed-Loop Evaluation)**: [@sparkle2820](https://github.com/sparkle2820)
- **Horizontal Track (Multi-Corpus Asset Expansion `H0`/`H1`, Canonical AST v3 Gate Hashing & YCB/GSO/DuoBench Qualification)**: [@Chenxibenxi](https://github.com/Chenxibenxi)

Gen2Sim-Forge builds upon the open-source robotics and graphics ecosystem, including [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp), [CoACD](https://github.com/SarahWeiii/CoACD), [gsplat](https://github.com/nerfstudio-project/gsplat), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [robosuite](https://github.com/ARISE-Initiative/robosuite), and [OpenVLA-OFT](https://github.com/moojink/openvla-oft).
