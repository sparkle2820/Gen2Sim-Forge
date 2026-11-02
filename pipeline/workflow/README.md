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

Current core/composed registries contain33/36operations. Existing asset pipelines and v3 identity/H1 components retain their accepted scope. Configure a new input through the shared Job/submission interfaces; retain each item outcome, including unsuccessful tasks. Fixed-budget camera comparisons are archived research evidence, reused by the production workflow.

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
