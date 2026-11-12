# Gen2Sim2Real workflow package

The independent batch core composes configured producers, imported assets/media, collision processing, controlled cameras, Gaussian appearance, complete scenes and real consumers. ConvexWarp-MJ is the repository name. ComfyUI is an optional frontend.

From the repository root:

```bash
python gen2sim.py nodes
python gen2sim.py validate workflow.json
python gen2sim.py run workflow.json --workspace run/example
python gen2sim.py validate-job job.json
python gen2sim.py run-job job.json --workspace run/job
```

The optional I/O overlay is `pipeline/requirements-workflow-io.txt`. Installed scene/policy/Gaussian runtime profiles select MuJoCo, LIBERO, Torch/gsplat/CUDA and Blender; source/runtime versions must agree. Remote LXC Hugging Face downloads use only `HF_ENDPOINT=https://hf-mirror.com`. Weights, user data, credentials and runtime bindings are external resources. Paid producer creation uses the configured central budget ledger.

Current core/composed registries contain36/39operations. Existing asset pipelines and v3 identity/H1 components retain their accepted scope. Configure a new input through the shared Job/submission interfaces; retain each item outcome, including unsuccessful tasks. Fixed-budget camera comparisons are archived research evidence, reused by the production workflow.

## Batch production yield

`run-job` automatically writes `production-summary.json` beside each batch result and returns its relative path. The summary counts configured items and requested stages, records executed/cached nodes and blocked downstream work, preserves task False separately from execution failure, and groups declared exports by artifact kind. Items, independent objects and episodes have separate counting units. Export counts describe the selected artifact contract; label quality, training eligibility and physical transfer retain their own evidence. Job/node timings are operational records with `performance_eligible=false`; local matched performance studies supply their own receipts.

`python -m workflow summarize-job WORKSPACE --output summary.json` reads an existing batch without running it. `--result batches/RUN_ID/result.json` selects an earlier frozen batch; member references must remain within that batch. Historical producer requests and budgets retain their original values. Optional refinement methods participate through declared workflow operations; stages absent from the graph contribute no requested-stage denominator.

Workflow graphs may opt into `"failure_policy": "continue_independent"`: a failed node keeps its error, descendants without usable inputs become `BLOCKED`, and independent nodes continue. The workflow and containing item remain `PARTIAL`; only successful or cached artifacts are exported. The default `fail_fast` raises at the first failure. Successful independent outputs remain cacheable; failed and blocked nodes supply no downstream artifacts. This supports visual/video production alongside an unsuccessful collision branch using the same declared processing rules.

## Data-dependent Job handoff

Ready-queue tasks and submission tasks may declare `artifact_dependencies` as a binding-name mapping. Each selector names `task`, `item`, `output` and `kind`. Supported kinds are `CalibratedObservations`, `GaussianAsset`, `SceneBundle` and `TexturedMeshAsset`. A named successful export in a COMPLETED/PARTIAL parent receipt releases that data dependency; `depends_on` continues to require whole-task completion. A missing or wrong-kind export blocks the consumer. Work with artifact dependencies stays on the same declared host as its source; explicit staging supplies cross-host data.

The consuming Job input is `{"kind":"queue_artifact","binding":"ready_video"}`. `import_job_observations`, `import_job_gaussian` and `import_job_scene` take the bound source reference and return their respective static artifact type. References freeze the parent batch/item/export and JSON identities; imports verify payload files, preserve source bytes/use permissions and add separate provenance. Caller-side `run_job(..., artifact_bindings=...)` supports the same contract. `source_model` facts remain in the upstream artifact records.

The queue saves resolved bindings with the dispatched task request, so recovery observes the same worker identity and frozen data source. Unknown parent acknowledgements provide no data readiness. Producer adapters receive their existing ledger/budget/execute/counter options; artifact bindings belong to the Job runner.

## Job-scoped Gaussian fitting

Job `execution.gaussian_worker_lifetime` accepts `request` (default) or opt-in `job`. Compatible fit/fit_generated requests in one Job share a sequential CUDA worker while each fit constructs fresh parameters, seed and optimizer. Importing bound observations may retain the worker; exclusive operations, runtime/environment changes, failures and Job exit release it. Worker receipts record tensor cleanup; persistent logs and startup/stop events live in the Job's gaussian-workers directory. The benefit depends on compatible multiple-fit batches.

Gaussian NPZ stores activated physical scales/opacities and unit quaternions. The export/readback render check compares canonical activated arrays before writing with the same arrays after loading, using the unchanged2e-5tolerance. `latent_to_export_render_max_difference` separately records the trained latent-to-format numerical change. The training loss/backward/optimizer loop retains its existing implementation. Fitting itself may vary between repeated GPU executions at the same seed; runtime comparisons report that variability rather than claiming bitwise parameter identity.

- `asset_metadata.schema_document`/`validate_card`: per-field physical/semantic sources, unknowns, representation identity and scene-instance values. Asset facts and effective scene physics have separate owners.
- `configure_scene_physics`: connected SceneBundle to SceneBundle; default `benchmark_controlled` preserves original dynamics, opt-in `asset_prior` applies sourced mass/COM/central inertia/friction at the existing geometry scale. Override input uses typed property records. Declared mass is preserved; COM/tensors follow source normalization and the binding transform. Inertia fallback is an explicit original-distribution prior. Friction is a geom tuple; condim and pair mixing remain the original model's rules.
- `capture_scene_annotations`: actual synchronized target-only RGB/visible boxes/masks/depth/poses and command/state records. Native geometry and Gaussian expected-depth roles are distinct. Cached render transforms and integration state have separate phases.
- `export_policy_supervision`: original three parameters plus optional paired `scene_annotations`/`family_splits`. Exact trajectory/task/control/backend/RGB binds labels; original teacher, command sources, outcomes and roles remain intact. Caller-declared family groups keep disjoint roles.
- `ActionChunkReader`: shared by the OFT feature consumer; raw RGB,8Dproprio,8x7commands and valid masks by default. Optional labels align to that raw raster, including boxes/K. Missing labels are ignored. Legacy absolute RGB and current relative packet references remain supported.

Typed scene diagnostics, full policy evaluations, data eligibility, optimizer/checkpoint evidence, robot MJWarp experiments and real transfer have their own records. CPU regression does not establish GPU/MJWarp robot-main experiments or deployment. No per-asset repair-to-success loop is part of production completion.

[Frozen engineering scope and acceptance](../../results/gen2sim2real_s1/production-v1-20261101/README.md). Sources: [physics configure](physics_profiles.py), [asset metadata](asset_metadata.py), [annotation capture](scene_annotations.py), [label association](annotation_bridge.py), [data reader](data_bridge.py), [feature/head consumers](learning_worker.py), [execution](engine.py), [Job](job.py), [submission](submission.py), [ready queue](ready_queue.py).

## Controlled camera video and texture export

`materialize_controlled_video` converts CalibratedObservations to a lossless RGB MP4, a browser-compatible preview and actual decoded training frames. Camera/mask/scale/property provenance and held-out views stay connected. The clip describes a static asset under known camera motion; video-model quality uses separate evidence. The optional `png_compression_level` on `import_textured_mesh` defaults to6, retaining compact transfer artifacts. Select1 for faster local encoding at the measured file-size cost; compression changes are part of the workflow cache fingerprint.

## Same-control main RGB reuse

Scene-policy evaluation cases accept `reuse_video_main: true`. At an unchanged control index and simulation time, the policy receives an owned copy of the main RGB already captured for the complete video. Wrist RGB is captured for each query. The reference setting is `false` (default); the option targets the current native/Gaussian simulation consumers with fixed camera configuration. A changed frame stamp takes the fresh-render path. Results preserve capture counts/wall time, reused-frame count, main-frame provenance, all query RGB, actions and complete videos.


## Geometric physical priors

The optional `workflow.geometry_prior` CLI computes uniform-solid volume, centre of mass and central inertia from a closed, oriented metric mesh. An explicit sourced density interval yields nominal mass/inertia and sensitivity bounds; its `scene_physics_properties` field is accepted by `configure_scene_physics` with `profile=asset_prior`. Input geometry remains immutable.

```bash
python -m workflow.geometry_prior /absolute/asset/visual.obj --units m --frame "asset local, +Z up" --density-min 400 --density-max 1200 --density-source task_declared --density-evidence "Explicit synthetic sensitivity scenario" --output prior.json
```

Source: [geometry_prior.py](geometry_prior.py), [physical consumer](physics_profiles.py). The interval is a supplied scenario; real material/density identification has a separate evidence source. The consumer writes principal moments and a proper wxyz quaternion, then checks the reconstructed body tensor using the existing readback tolerance.

## Bounded CPU preparation

The optional [cpu_batch.py](cpu_batch.py) runner executes local CPU preparation
items in isolated POSIX child processes, each with its own persistent Job
workspace and CUDA hidden. `run_job(..., item_ids=[...])` keeps the original
Job path base and selects items in their declared order; its default remains
the complete sequential Job.

```bash
python gen2sim.py run-cpu-batch prepare.json --workspace runs/prepare --max-workers 3
```

`run_cpu_batch` returns ordered item outcomes and an `exports` mapping containing
the existing immutable JobExportRef records for ready scenes/observations.
Explicit repeated calls reuse the original engine's input/config cache checks.
Creation/planning budgets are zero; accepted input kinds and CPU operations are
listed in `CPU_SOURCES` and `CPU_OPERATIONS`. Parent deadlines and CLI
SIGINT/SIGTERM reclaim the owned worker process groups.
