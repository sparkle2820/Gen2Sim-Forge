# Hyper3D cohort and automated throughput

Three new Rodin/Hyper3D Gen-2 assets were invoked through Volcengine Ark: mug, milk carton and tomato-sauce bottle, each generation seed1101. The legacy seed42mug is a separate pilot. All3new outputs retain textured visuals, asset cards,24training/8held-out cameras, actual controlled video and4000-point/1600-update Gaussian fits. The clips depict a static asset under known camera motion; generated-video efficacy requires its own evidence.

| New output | Scene production | Native task | Gaussian task |
|---|---|---|---|
| Milk carton | completed |0/5|1/5|
| Mug | completed |0/5|0/5|
| Tomato-sauce bottle | collision simplification blocked | blocked | blocked |

[Acceptance](acceptance.json) retains3independent generated assets,20complete episodes and10planned episode slots blocked before execution. Ten native/Gaussian pairs preserve scene, BDDL, original predicates and initial-state identities. Episodes use suite-matched fixed policies, seed7, env_seed0 and initial states0..4. Original success and suite horizons remain unchanged. Video includes the initial state, every task control and20frozen terminal-display frames; raw10settling controls are recorded separately. Three request outputs do not estimate model-level seed variance; repeated initial states are nested within assets.

[The tomato-source diagnosis](tomato-simplification-diagnosis.json) distinguishes source and processing: its500000-face collision input is closed and oriented; fixed20000-face quadric simplification loses closedness. The raw output and successful visual/Gaussian branch remain available. Existing image-conditioned cohorts, the new text-conditioned bottle/carton/mug cohort and their different quality/shape conditions are reported separately.

[Three paired visual-export replays](png-export-benchmark.json) on the same4Ksource give median6.97s at PNG level6 versus2.85s at level1, with identical visual mesh bytes and decoded texture arrays. Export size increases35.2MB to42.2MB. This is a local CPU export result; the full pipeline includes generation, transfer, preparation, fitting and consumption. `import_textured_mesh` exposes `png_compression_level`: default6keeps compact artifacts, while1provides faster local encoding at the stated size cost. Its configured value participates in cache identity.

The shared [workflow entry](../../../pipeline/workflow/README.md) provides33core/36composed operations. CPU workflow/texture regression:175passed/1skipped. Delivered-source regression:178passed/2skipped (CPU Torch/CUDA test and the deployed copy's full-repository prose scan). Full checkout index:9passed. Actual fits ran across the local GPU and bothLXC GPUs; unstable bulkSSH publication led to local resident suite batches for all20policy episodes.

[Compute accounting](compute-accounting.json) records7958command controls and995policy queries. CUDA appearance/fitting, native MuJoCo physics, robot MJWarp main experiments and real-object transfer have separate acceptance. New policy-training updates0. Additional paid creates are locked at0;27planned rows remain unsubmitted. Accepted-task cost is an estimate, with the actual account bill unchecked. The local handoff supplies exact raw inputs, complete scenes, trajectories, all videos, reproducibleRplots and content-addressed restoration; model weights and private credentials are external resources.
