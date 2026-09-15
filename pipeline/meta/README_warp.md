# mujoco_warp GPU backend — usage

`WarpVecEnv` (scripts/warp_vec_env.py) — N worlds in one `mjw.Data`, one GPU
`mjw.step`, so throughput scales with the number of parallel envs. State
observations (qpos/qvel/body poses) by default; batched IMAGE rendering via
mujoco_warp's built-in ray tracer (`enable_render()`/`render()` — pure CUDA,
no GL, renders all N worlds at once, works headless); raw `ctrl` action space;
for large-scale GPU RL.

> Note: an earlier `WarpSimWrapper` facade (a single-world MjSim impersonation
> driven through robosuite's CPU controller, ~119× slower than CPU mujoco — a dead
> end for RL) was **removed** on 2026-07-06, and the installed robosuite/LIBERO
> were reverted to clean. `WarpVecEnv` is the only warp backend now.

## Environment

Use the official PyPI package on Python 3.10 or newer:

```bash
pip install "mujoco-warp>=3.13.0,<4" "mujoco>=3.13.0"
export MUJOCO_GL=osmesa  # only needed while LIBERO compiles the host MjModel
```

MJWarp rendering itself does not need OpenGL. A source checkout is supported for
development, but its repository root (the directory containing the
`mujoco_warp/` package) must be on `PYTHONPATH`. Do not put the checkout's parent
directory there: Python may resolve an empty namespace package.

The minimum version is intentional, and it has moved twice. A 500-world,
220-control-step stress test on the original LIBERO collision model produced
non-finite worlds with the 2026-06-17 source commit `f2203cb`; `mujoco-warp
3.10.0.2` completed the same test with zero failures. The floor moved again to
`3.13.0` on 2026-09-15 when the whole stack was upgraded (see the W7 entry in
`CHANGELOG.md`): `mujoco-warp 3.13` requires `mujoco>=3.12`, and MuJoCo 3.10
removed `mjData.qM`, so the two cannot be mixed. These are measured
compatibility floors, not machine-specific patches.

Two consumers outside this repo need a source edit under 3.13, because
robosuite 1.4.1 predates both binding changes:

* `robosuite/utils/binding_utils.py` — `get_joint_qpos_addr` and
  `get_joint_qvel_addr` test `joint_type in (mjJNT_HINGE, mjJNT_SLIDE)`, which
  is `False` for every joint once the enum stops comparing equal to a numpy
  int. Wrap both sides in `int()`.
* `robosuite/controllers/base_controller.py` — the OSC mass matrix reads
  `sim.data.qM`, removed in MuJoCo 3.10. Branch on `hasattr(data, "qM")` and
  call `mj_fullM(m, d, dst)` otherwise.

Both patches, and the diffs as applied on the GPU box, are archived under
`results/gen2sim2real_s1/w7-20260915T040000Z-0c3b985-mj313-switch/patches/`.

## Run the throughput benchmark (the proof)

```bash
python scripts/warp_vec_bench.py --worlds 1,64,256,1024,4096 --con 1024 --jac 1600
```
Reports env-steps/s vs #worlds, a determinism check, and a single-world CPU
reference. Budgets (`--con/--jac`) are PER WORLD (make_data semantics) — memory
stays nearly flat in N, so thousands of worlds fit even on the 8 GiB laptop.

For the physics-fidelity gate, drive the original CPU MuJoCo and Warp models
with the same nonzero PD position-control sequence:

```bash
python scripts/warp_vec_bench.py --worlds 1 --steps 20 \
  --position_control --verify_controlled --con 1024 --jac 1600
```

On the laptop this measured max `qpos` / `qvel` differences of roughly
`1.0e-5` / `8.4e-5` after 100 simulation steps. The `--simplify` training
variant is intentionally a different collision model and diverges more; do not
use it for the final cross-engine fidelity claim.

Measured on the RTX 5060 laptop (libero_spatial task 0, contacts ON, corrected
per-world budgets; determinism PASS, zero overflow):

With CUDA-graph capture (default; ~20× over eager — the small-N "floor" was
kernel-launch overhead, not physics; graph-vs-eager physics verified identical
to float-noise level):

| N | simplified (con=64/jac=128), laptop 5060 |
|---|---|
| 32 | 59,770 (94×) |
| 256 | 360,850 (566×) |
| 1024 | 700,093 (1099×) |
| 2048 | **777,240 env-steps/s (1220× CPU, 2.7 GiB)** |

ms/iter is nearly flat (simplified: 16.9→27.6 ms from N=1→2048). The earlier
"superlinear collision wall" was mostly a budget-allocation bug (nconmax/njmax
are per-world; we were multiplying by N, allocating budget·N² total). On the
3090, push N higher still.

## AABB collision baseline (historical speed-up)

LIBERO Spatial task 0 contains two black-bowl instances with 40 collision boxes
each (80 total). `scripts/warp_collision_simplify.py` merges each task object's
collision cloud into one bounding box (robot + arena kept as-is): 191 → 61
collision geoms, so a much smaller per-world budget suffices (con 1024→64,
jac 1600→128) and per-step cost drops (e.g. N=256: 6.8k → 13.4k
env-steps/s ≈ 2×).

Note (history): before the budget-semantics fix this was credited as "the real
throughput lever" — most of that observed win was actually the budget·N² bug.
It remains a measured ~2× throughput baseline on that configuration.

It is a **coarse** approximation (objects become boxes → grasp/insert fidelity
drops). Keep it as a throughput and ablation baseline, not the default for
effective policy training or final validation. Exclude specific bodies via the
`keep=` list.

## CoACD collision-asset candidates

The fidelity-oriented asset route uses
[CoACD](https://github.com/SarahWeiii/CoACD) to decompose a visual triangle mesh
into recorded convex collision parts. Version 1.0.11 is the currently validated
version. The tools never modify source meshes or MJCF: output roots must be new,
writes are atomic, and SHA256 hashes, scale, parameters, versions, elapsed time,
and mesh statistics are recorded.

### Artifact identity is part of the runtime contract

A fixed CoACD version, seed, input mesh, and parameter set do **not** guarantee
byte-identical output across machines. CoACD may return the same convex parts in
a different order when its parallel work completes differently. In a measured
cross-machine regeneration, all 28 part hashes matched as a multiset, but their
order and therefore `index.json` differed.

Do not regenerate an asset beside a checkpoint and assume that it is equivalent.
Generate and qualify an artifact once, then retain its complete `index.json`,
asset manifest, and every referenced OBJ. The runtime verifies all part hashes,
and Flow+MJWarp checkpoints record the exact `coacd_index_sha256`; resume fails
closed if that identity changes. If asset licensing prevents redistribution,
each user must run the full visual, Graph, expert-success, and throughput gates
on their locally generated artifact and freeze that artifact before training.
The resulting checkpoint is compatible only with that qualified artifact.

An experimental canonical-order schema produced byte-equivalent outputs across
the two test machines, but its dynamic gate regressed from 40/40 to 39/40
official-success worlds. It was rejected rather than trading task semantics for
deterministic serialization. The supported loader therefore continues to use
the qualified schema-1 artifact contract.

Install the isolated asset-tool dependencies and run the fast tests:

```bash
python -m pip install -r requirements-assets.txt
python scripts/test_coacd_asset_pipeline.py
python scripts/test_mjcf_coacd_candidate.py
python scripts/test_mjcf_collision_audit.py
```

Audit a compiled LIBERO task before changing any asset:

```bash
python scripts/mjcf_collision_audit.py \
  --suite libero_spatial --task_id 0 \
  --json /tmp/libero_spatial_t0_collision_audit.json
```

For meter-scale scans, apply the scale from the source MJCF before decomposition
and use `--real-metric` so `--threshold` is interpreted in meters. This example
creates 28 convex parts for the black bowl without touching LIBERO:

```bash
COACD_OUT=/tmp/akita_black_bowl_coacd
python scripts/coacd_asset_pipeline.py \
  --input LIBERO/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.obj \
  --output-root "$COACD_OUT" --scale 0.7 0.7 0.7 \
  --real-metric --threshold 0.005 --max-convex-hull 32 \
  --decimate --max-ch-vertex 64 --seed 0
```

Build a self-contained candidate asset directory. The first collision geom is
used only as a physical-attribute template; inconsistent per-geom attributes or
per-geom `mass` fail closed. If the source body relied on density-derived
inertia, the generator records and freezes its compiled mass, inertia center,
principal axes, and diagonal inertia so the geometry A/B does not silently
change dynamics.

```bash
CANDIDATE_OUT=/tmp/akita_black_bowl_coacd_candidate
python scripts/mjcf_coacd_candidate.py \
  --mjcf LIBERO/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.xml \
  --coacd-output "$COACD_OUT" --output-root "$CANDIDATE_OUT" \
  --body object --collision-group 0 \
  --translation 0 0 0.0015942

python scripts/mjcf_collision_audit.py \
  --mjcf "$CANDIDATE_OUT/akita_black_bowl.xml" \
  --json /tmp/akita_black_bowl_candidate_audit.json
```

Use MuJoCo's supported passive viewer on a machine with a display. Keys `1`,
`2`, and `3` show collision, visual, and overlay modes. Group 0/1 is the LIBERO
convention; other MJCFs can pass `--collision-groups` and `--visual-groups`.

```bash
MUJOCO_GL=glfw python scripts/mjcf_collision_audit.py \
  --mjcf "$CANDIDATE_OUT/akita_black_bowl.xml" \
  --viewer --mode overlay
```

The translation above is specific to this black-bowl candidate, not a CoACD
default. The visual OBJ/CoACD hulls and the hand-authored collision boxes had
different lowest support surfaces. Replacing boxes without compensating for that
changed the resting/contact height and reduced the official expert result to
1/40 worlds. Aligning the body-local support surface required `+0.0015942 m` in
Z. The manifest and every runtime/checkpoint collision contract record this
value explicitly.

The complete Spatial task 0 comparison (two black bowls) was:

| Collision variant | Task collision geoms | Official expert success |
|---|---:|---:|
| Original hand-authored boxes | 191 | 39/40 worlds |
| 28 hull, no support translation | 167 | 1/40 worlds |
| 28 hull, `Z=+0.0015942 m` | 167 | **40/40 worlds** |
| 14 hull, same translation | 139 | 35/40 worlds |
| 16 hull, same translation | 143 | 34/40 worlds |
| Whole-task AABB simplification | 61 | coarse throughput baseline only |

The 14/16-hull failures were primarily outside LIBERO's official 3 cm XY gate,
not a remaining height-only error, so both candidates were rejected. The final
28-hull candidate preserved compiled body mass/inertia exactly and passed the
split-step CUDA Graph equivalence gate (`qpos 4.47e-8`, `qvel 5.36e-7`) and all
five demonstrations in eight MJWarp worlds each, with CPU LIBERO
`_check_success` making the 40 final decisions.

After rejecting the canonical-order experiment, the retained schema-1 artifact
was rechecked with the current formal tools. Graph/eager equivalence passed at
`qpos 7.451e-9` and `qvel 1.676e-7`; all five demonstrations again completed
8/8 worlds, for 40/40 CPU LIBERO decisions.

Lower geom count did not translate into a useful MJWarp speed-up. On an RTX
3090, `N=1024`, 100 steps x 5 repeats, median bare-physics rates were:

| Collision variant | MJWarp physics world-steps/s |
|---|---:|
| Original | 199,804 |
| 28 hull, no translation | 204,163 |
| Final 28 hull | 197,054 |
| Rejected 14 hull | 229,507 |
| AABB baseline | 368,095 |

The final candidate is about 1.4% below the original in this measurement, which
is effectively no gain. It remains an opt-in reproducible fidelity candidate and
proof that runtime overrides work; the original collision model remains the
default. The final translated candidate was also inspected in MuJoCo's passive
viewer and in top/oblique/side collision-only, visual-only, and overlay views:
the cavity remains open, the hulls follow the inner/outer walls and base, and no
gross protrusion or large gap was visible. This is an asset-specific visual gate,
not permission to skip the same inspection for another mesh. CPU MuJoCo did
benefit by roughly 2x, but that is not the target rollout engine and is not
evidence of MJWarp training acceleration.

### Normalized-threshold and deeper-MCTS follow-up

A 2026-07-17 follow-up tested the narrower 10--20 hull range with PCA and a
larger MCTS search. Turning real metric off changes the threshold's meaning: the
old `0.005` would be a normalized value, not 5 mm. The primary matrix therefore
used the CoACD 1.0.11 source conversion for this mesh,
`0.005 * 2 / 0.1117781 * 0.8 = 0.071570370225`, preserving approximately the
same concavity scale while changing the mode.

The selected parameters are:

```text
real_metric=false, threshold=0.071570370225, max_convex_hull=15,
mcts_max_depth=5, mcts_nodes=40, mcts_iterations=250,
pca=true, decimate=true, max_ch_vertex=64, seed=0,
part_translation=[0, 0, 0.0015942]
```

Generate this candidate without `--real-metric` (its absence is intentional):

```bash
COACD_OUT=/tmp/akita_black_bowl_h15_n40_pca
python scripts/coacd_asset_pipeline.py \
  --input LIBERO/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.obj \
  --output-root "$COACD_OUT" --scale 0.7 0.7 0.7 \
  --threshold 0.071570370225 --max-convex-hull 15 \
  --mcts-max-depth 5 --mcts-nodes 40 --mcts-iterations 250 \
  --pca --decimate --max-ch-vertex 64 --seed 0
```

`mcts_nodes=50` was also tested as requested, but CoACD's upstream README lists
40 as the documented maximum. The asset CLI rejects values above 40 unless
`--allow-experimental-mcts-nodes` is explicit. The node-40 candidate was better:
15 hulls, 1,854 collision faces, 79.6 s offline generation, a lower CoACD
hull-cap warning bound, and higher MJWarp throughput than the node-50 candidate.

PCA did not leave the output in principal-axis coordinates. Upstream calls
`RevertPCA` and `Recover` before returning parts; measured union-center drift was
below 0.12 mm, and top/oblique/side collision/visual overlays showed no axis
swap, closed cavity, or gross protrusion. MuJoCo compilation and frozen
mass/inertia checks passed with zero delta.

The selected candidate passed Graph/eager equivalence and a final
`5 demos x 8 worlds --require_all` gate at 40/40. Three interleaved RTX 3090
benchmark rounds (`N=1024`, 100 steps x 5 timing windows, CUDA Graph,
`con=1024/jac=1600`) measured:

| Collision variant | Round 1 | Round 2 | Round 3 | Median | Relative |
|---|---:|---:|---:|---:|---:|
| Original | 207,383 | 206,785 | 206,510 | 206,785 | 1.000x |
| 15 hull, node 40 | 242,165 | 242,018 | 242,478 | 242,165 | **1.171x** |
| 15 hull, node 50 | 231,664 | 232,154 | 231,008 | 231,664 | 1.120x |

This supersedes the performance conclusion for the black-bowl candidate, but
does not erase the 28-hull baseline above. The 15-hull artifact is the current
opt-in promotion candidate. It is not a project-wide default until the same
immutable asset contract passes a real Flow+MJWarp update and longer stability
gate. Its qualified `index.json` SHA256 is
`91e61ae67bc18d2c4a0855dd8454fbd1ee26d4bcc1ab45d4bb40dc71eb297957`.

The in-memory task override is shared by the graph, expert, benchmark, and Flow
training entry points and never edits a LIBERO asset file:

```bash
COACD_OUT=/path/to/recorded/akita_black_bowl_coacd
BODIES=(akita_black_bowl_1_main akita_black_bowl_2_main)

python scripts/test_warp_torque_osc_graph.py --device cuda \
  --coacd_output "$COACD_OUT" --coacd_bodies "${BODIES[@]}" \
  --coacd_translation 0 0 0.0015942

python scripts/test_warp_torque_osc_libero.py --device cuda --cuda_graph \
  --worlds 8 --demo_ids 0,1,2,3,4 --require_all \
  --coacd_output "$COACD_OUT" --coacd_bodies "${BODIES[@]}" \
  --coacd_translation 0 0 0.0015942

python scripts/warp_vec_bench.py --worlds 1024 --steps 100 --repeats 5 \
  --coacd_output "$COACD_OUT" --coacd_bodies "${BODIES[@]}" \
  --coacd_translation 0 0 0.0015942 --con 1024 --jac 1600
```

### Full LIBERO object-asset threshold curves

`coacd_all_assets_curve.py` builds a resumable face-count-versus-threshold
sweep over object assets found in LIBERO's stable scanned, HOPE, and TurboSquid
collections. It prepares canonical experiment inputs without modifying LIBERO.
The exceptional `simple_rack` input is made watertight by merging texture seams
and applying a `manifold3d` boolean union to its 15 solids; the source OBJ and
MJCF remain unchanged.

```bash
python -m pip install -r requirements-assets.txt

python scripts/coacd_all_assets_curve.py \
  --mode all \
  --artifact-root /path/to/coacd_all_assets_curve \
  --asset-python "$(command -v python)" \
  --thresholds 0.04 0.05 0.06 0.071570370225 0.085 0.10 0.12 \
  --max-convex-hull 20 \
  --mcts-max-depth 5 --mcts-nodes 40 --mcts-iterations 250 \
  --preprocess-resolution 50 --resolution 2000 \
  --pca --max-ch-vertex 64 --seed 0 \
  --cpu-affinities 0-3 4-7
```

Each CPU affinity owns one subprocess at a time. Use one affinity on a small
machine; add disjoint groups only after checking that co-located training is not
slowed. Per-point JSON and CoACD outputs are written atomically, completed work
is retained across restarts, and an output published just before an interrupted
parent runner is recovered rather than regenerated.

With `real_metric=False` (the default and intentional setting above), the x
axis is the exact normalized termination threshold passed to CoACD, not a
distance in meters. CoACD 1.0.11 does not expose the achieved final concavity
through its public API. Its occasional `Max concavity` hull-cap warning refers
to the next considered merge, so the runner records it separately and never
labels it as an achieved output metric. Final reports are:

```text
reports/all_assets_faces_vs_configured_threshold_overview.png
reports/all_assets_faces_vs_configured_threshold_detail.png
reports/curve_points.csv
reports/curve_points.json
reports/methodology.json
```

These curves are an offline geometry screen, not a promotion gate. A lower face
count does not by itself imply higher MJWarp throughput or preserved task
semantics, and a source asset made from a few hand-authored primitives may be
better than any decomposition of its visual mesh. Promotion still requires the
MuJoCo/LIBERO semantic replay, MJWarp Graph/eager equivalence, multi-view
collision inspection, and end-to-end throughput gates described above.

## RL training (minimal PPO)

`scripts/warp_ppo.py` is a self-contained PPO (CleanRL/Isaac-Gym style) where the N
warp worlds ARE the vectorization. For learnability it uses **position control**
(`scripts/warp_position_control.py`, PD servos — raw torque control of pick-place
is near-unlearnable), **reach shaping** (`--reach`), and a real control timestep
(`--control_freq` sets sim substeps per action).

The position-control helper converts torque motors but preserves actuators that
are already position servos. This matters for LIBERO, whose gripper ships with
its own substantially stiffer servo gains; replacing every actuator with one
arm gain changes the task's grasping semantics.

The portable monitored runner performs a demonstration reward check (optional),
controlled CPU-vs-MJWarp fidelity check, API smoke, and full-world contact-budget
smoke before it starts a formal run. Paths, GPU, task, budgets, and world count
are environment variables rather than server constants:

```bash
GPU=0 RUN_TAG=spatial_t0_staged WORLDS=512 ITERS=1000 \
  RUN_DEMO_SMOKE=1 bash scripts/run_warp_ppo_monitored.sh
```

The current fidelity-oriented default uses the **original collision model**,
staged potential-difference reward, persistent per-world PD targets, and
`--fail_on_unstable`. Collision simplification remains an explicit speed variant;
it is not used for the formal fidelity result.
Pipeline health is visible before sparse success: metrics include reach/grasp/
lift/transport/place scores, latched grasp/lift/transport milestone occupancy,
non-finite reward count, and unstable-world count. Final task success is still
validated with original CPU MuJoCo and LIBERO `_check_success`; the CPU harness
does not participate in training rollout physics.
The run writes `metrics.jsonl`, `latest.pt`, `best.pt`, and a legacy model-only
`ppo_actorcritic.pt`. Resume an interrupted run with the same configuration plus
`--resume runs_warp_ppo/spatial_t0/latest.pt`; `--iters` is the final target.

## Live GUI (frames rendered BY mujoco_warp)

`scripts/warp_vec_gui.py` shows a window whose every frame is ray-traced by
mujoco_warp's batch renderer (refit_bvh → render → get_rgb) — native MuJoCo
GL/viewer is NOT involved. `--mode kinematic` (replay the demo's recorded states)
or `--mode dynamics` (true warp physics). Holds on the last frame until you close
the window (or q/Esc); `--loop` repeats. `--camera` picks any model camera,
`--res`/`--display`/`--shadows` control quality.
```bash
PYTHONPATH=~/sim/mujoco_warp python scripts/warp_vec_gui.py --task_id 0
```
There is also mujoco_warp's own interactive tool: `mjwarp-viewer <mjcf/.mjb>`
(steps physics in warp; its window uses the passive viewer for display).

## Use in code

```python
from warp_vec_env import WarpVecEnv
env = WarpVecEnv.from_libero("libero_spatial", task_id=0, num_worlds=1024,
                             simplify_collision=True,          # training-speed variant
                             libero_reward=True,               # batched task reward/success
                             nconmax_per_world=64, njmax_per_world=128)
env.enable_render(width=128, height=128, camera="agentview")   # optional images
imgs = env.render()                    # (N,128,128,3) uint8, ray-traced by mjw
# enable_render activates ONLY that camera (all-7 default wasted ~6/7 of rays)
# and renders geom group 1 (visual) — group 0 is robosuite collision geometry.
obs = env.reset()                      # {"qpos": (N,nq), "qvel": (N,nv)} (GPU warp arrays)
act = ...                              # (N, nu) raw actuator ctrl (torque)
obs, reward, done, info = env.step(act)   # reward (N,), done (N,) = task success
t = env.as_torch()                     # zero-copy CUDA views (needs sm-matching torch)
```

## Reward / task success (RL)

`scripts/warp_libero_reward.py` builds a **batched** reward/success for a LIBERO
task's BDDL goal from MJWarp qpos/qvel/body-xpos state. Staged mode tracks
two-finger reach/grasp, lift, transport, release, and placement independently per
world. It rewards potential change instead of paying a positive state reward on
every step, so hovering cannot farm return. Stage state, base height, and prior
potential are checkpointed and restored exactly.

The supported goal predicate is currently `on(A, B)`. Unsupported or mixed BDDL
goals fail fast by default instead of silently training on a partial objective.
The 3 cm geometric gate mirrors LIBERO's object-on-object center-distance check,
but GPU training still lacks LIBERO's exact contact predicate. Therefore only the
CPU validation harness may report official task success.

Manipulator names are auto-discovered from the compiled model and can be
overridden with `--eef_body`, `--finger_tip_bodies`, and `--gripper_joints`.
This removes Panda/LXC naming assumptions while keeping unsupported robot or goal
types explicit.

## Flow-matching integration

The included state-MLP PPO remains a lower-level test of MJWarp rollout, reward,
control, reset, and checkpoint behavior. The supported Flow path is
`flow_mjwarp_ppo.py`: a Qwen-conditioned Flow UNet produces 7D LIBERO actions,
`WarpTorqueOSC` recomputes torque control on every MJWarp substep, and the batched
MJWarp state drives reward, reset, and PPO updates. CPU MuJoCo is not in the
training rollout; it remains the numerical and final `_check_success` judge.

The earlier joint-position DLS prototype is retained in `warp_osc_adapter.py`
and `test_warp_osc_libero.py`; its historical 3/5 expert result should not be
confused with the newer torque-OSC route. The torque path uses MJWarp's public
`step1`, `step2`, `jac`, and sparse inertia data while preserving the original
arm torque motors and gripper position servos.

Use the portable monitored runner with an explicit upstream Flow repository and
checkpoint:

```bash
PYTHON=/path/to/flowmatch-qwen/bin/python \
  FLOW_ROOT=/path/to/flow_matching CHECKPOINT=/path/to/cp-qwen_lora-latest.pth \
  GPU=0 RUNTIME_CHECK_ONLY=1 \
  bash scripts/run_flow_mjwarp_ppo_monitored.sh

FLOW_ROOT=/path/to/flow_matching CHECKPOINT=/path/to/cp-qwen_lora-100.pth \
  PYTHON=/path/to/flowmatch-qwen/bin/python \
  GPU=0 WORLDS=384 ITERS=1000 RUN_TAG=spatial_t0_flow \
  bash scripts/run_flow_mjwarp_ppo_monitored.sh
```

The runtime-only mode checks the actual Python executable, all Flow-Qwen,
MuJoCo, and MJWarp imports, validated version bounds, CUDA visibility, and the
upstream policy adapter without beginning a rollout. It catches selecting an
incompatible environment (including a missing indirect `zarr` dependency)
before allocating a formal run. Both Hub libraries default to offline mode, so
all checkpoints and Qwen cache files must already be local.

The runner then checks the action distribution, short-horizon CUDA-graph
ordering, an end-to-end actor update, finite metrics, Graph activation, KL,
saturation, and unstable worlds. `RUN_DEMO_GATE=1` also runs official expert
actions through MJWarp and validates final states with CPU LIBERO. Enabling a
CoACD override requires this gate and propagates the same asset key, manifest
SHA256, body names, part count, and translation into metrics/checkpoints. Resume
fails closed if that collision contract changes.
Policy updates are transactional when `target_kl` is enabled: Flow/logstd
parameters and their optimizer state are restored if an independent post-step
probe exceeds the KL limit, while the critic update may remain.
For float32 singularity stress, `OSC_MATRIX_DAMPING` exposes the torque
controller's nonnegative operational-space damping term; keep the default zero
unless the expert semantic gate and a long stability run validate another value.

Do not compare its training rate directly with the bare `warp_vec_bench.py`
number. A bare physics step has fixed actuator control and no OSC, rendering,
reward, Flow inference, or backward pass. One 20 Hz policy control step here
contains 25 physics substeps plus closed-loop OSC. On an RTX 3090, measured
reference points for the original collision model were:

| Contract | Worlds | Aggregate rate |
|---|---:|---:|
| bare `mjw.step`, CUDA Graph | 1024 | 517,584 physics world-steps/s |
| torque OSC, CUDA Graph | 256 | 2,432 control world-steps/s (60,800 physics world-steps/s) |
| full Flow training, CUDA Graph | 384 | about 970-1,245 control world-steps/s |

These are different units and workloads. The full 384-world result is the
relevant throughput claim for the coexistence pipeline.

The final 28-hull candidate also completed a real Flow-Qwen/MJWarp update smoke
from offline checkpoint Epoch 280: 16 worlds, CUDA Graph captured, two of two
policy updates accepted, zero unstable worlds, and a nonzero Flow-parameter
delta (`2.328e-10`). Its measured 64.1 control world-steps/s is a tiny smoke
configuration dominated by Flow inference/backward and must not be compared to
the bare-physics table. It proves the collision override and learned actor are
in the same live training process; it does not establish useful learning or a
CoACD throughput gain.

## Official MJWarp limits

The upstream MJWarp documentation currently lists unsupported or incomplete
MuJoCo features including PGS/noslip, plugin actuators and sensors, the
IMPLICITFAST midpoint feature, and some experimental flex behavior. Public users
must run the fidelity and stability gates for their own model instead of assuming
drop-in equivalence for every MJCF.

Notes / follow-ups:
* Action space is MuJoCo actuator `ctrl`, not robosuite OSC. By default this is
  raw torque; `warp_ppo.py --position_control` converts the compiled model to PD
  position servos and scales normalized actions to joint limits.
* Reward is pluggable via `reward_fn(env)->(reward[N], done[N])`; `libero_reward=True`
  wires the LIBERO goal automatically. Predicates beyond `on` (in/open/stack/…) are
  not yet implemented (they warn and are skipped).
* Image observations are available: `env.enable_render(...)`; then `env.render()`
  → (N, H, W, 3) — mujoco_warp's ray tracer, batched over all worlds, no GL.
* torch zero-copy interop needs a torch build matching the GPU arch. The laptop's
  torch predates RTX 5060 (sm_120) so torch compute is unavailable there; the
  3090 (sm_86) is fine.
