# Local full-episode rendering reuse

A scene-policy case can set `reuse_video_main: true`. For the same control index and simulation time, the policy receives an owned copy of the main RGB already captured for the complete video; wrist RGB is captured on every query. A changed stamp takes the fresh path. The reference/default is false. Current scope is fixed-camera native/Gaussian simulation consumers.

## Direct local measurements

| Fixed milk task | Native | Gaussian mixed |
|---|---:|---:|
| Paired replays |3|3|
| Fresh capture calls per episode |351|299|
| Reuse capture calls per episode |316|269|
| Median paired full-pipeline time reduction |5.93%|5.74%|
| Pairwise reduction range |5.74-6.92%|5.14-6.48%|

[Raw pairs](pairs.csv) and [acceptance](acceptance.json) preserve every result. Percentages are calculated within each matched pair before taking the median. Timing spans the resident-policy evaluate call through result serialization: environment construction, control, inference, capture and complete video writing. A full warmup episode is separate. All performance runs use the same localRTX4070TiSUPER; no LXC transfer, connection or queue time enters the comparison.

A second-geometry cup/Gaussian pair verifies equal query RGB/proprioception, actions, qpos/qvel, original task results and raw video frames. Its first case includes model loading, so its wrapper times remain operational and its performance-change field is null. There are15complete episodes:1warmup,12primary performance episodes and2secondary validation episodes. All7pairs are exact. Original task horizons/predicates, scene assets, camera settings, checkpoint and seed settings are shared.

This measures one initial state and3performance repetitions per milk backend, with one secondary cup pair. It is a runtime/observation-supply result. Generation samples, model success-rate estimates, training benefit and real-object transfer retain their own experiment units.

[The timing policy](measurement-policy.md) uses local matched-config performance measurements. LXC connection/transfer/queue times are operational logs; multiGPU hours are resource accounting. Affected historical wall time is isolated and repeated locally. Corrections require independent measured boundaries with raw and removed components retained. This batch uses direct local measurements with no subtraction.

[Workflow configuration](../../../examples/gen2sim/reuse-video-main.json) connects an existingSceneBundle to the shared policy consumer. It selects the reuse case option through the normal interface. [Implementation](../../../pipeline/workflow/policy_evaluation.py) records capture counts/wall time, reuse count and query-frame provenance. Main/wrist pixels, state, actions and every raw video image remain identical across paired modes. New paid requests, Gaussian fits and policy-training updates are0.

CPU workflow and texture regression:176passed/1skipped. Actual localCUDA policy and Gaussian observations are validated by the complete paired episodes; CPU regression does not establish robotMJWarp main experiments or deployment.
