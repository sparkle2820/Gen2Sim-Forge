# 调研报告 2（子代理，2026-09-18，原文照录）：生成轨道视频作多视角重建输入的已发表证据（2025–2026）

来源约定：子代理打开过的页面给 URL；「search-snippet only」「prior knowledge」「UNVERIFIED」的项子代理没打开，本轮主线程也没有再核。

---

# Report: generated orbit videos as multi-view input for 3D reconstruction (2025–2026)

## Headline conclusions

| Section | Conclusion |
|---|---|
| (1) Measured 3D-consistency / pose-recoverability of generated orbit videos | Yes, a reconstruction-based benchmark exists as of June 2026 (GeoT2V-Bench: VGGT poses → DeformableGS → static MedianGS proxy → re-render error, 3,840 reconstructions over 12 open-weight configs). It benchmarks **open-weight** models only; per-model numbers could not be opened (HTML 404). Two metric papers (GeCo, MEt3R-style) and one orbit-reconstruction pipeline (OrbitForge, VGGT-based) exist; OrbitForge reports coverage, not PSNR/pose error. |
| (2) Hailuo / MiniMax H3 | **No published evaluation of Hailuo or H3 outputs for 3D reconstruction was found** (searched arXiv/HF/MiniMax). H3's model card documents **no camera control** (no orbit/turntable command, no numeric poses). The Director models' official page mentions "pre-set camera settings" without listing them; "orbit" appears only on third-party pages. |
| (3) First-and-last-frame between two known poses | Yes: GaussVid (Aug 2026) extends Wan2.1-VACE FLF conditioning with Plücker-encoded **given** poses. Dual-anchor beats first-frame-only by **+0.63 dB** and no-anchor by **+0.84 dB** (downstream 3DGS PSNR on DL3DV). H3 has an FL2VA (0/1/2 images) mode but no pose input. |
| (4) Open camera-controllable I2V accepting numeric poses, 16–24 GB | Verified this session: Stable Virtual Camera (1.3B, 576p, any number of input views, non-commercial) and ReCamMaster-Wan2.1 (Apache-2.0 on HF; video-to-video, not I2V). VRAM numbers for both were **not** in the pages fetched. Wan-Fun Control-Camera, Uni3C, TrajectoryCrafter, GEN3C, Aether etc. are prior knowledge, unverified here. |

---

## (1) Evidence that generated orbit videos were tested for 3D consistency / pose recoverability

**Opened this session**

- **GeoT2V-Bench: Benchmarking 3D Consistency in Text-to-Video Models via 3D Reconstruction** — arXiv [2606.24829](https://arxiv.org/abs/2606.24829), v1 submitted 2026-06-23.
  - Pipeline (abstract, verbatim): "estimates per-frame camera intrinsics and poses with VGGT-style geometry estimation, fits DeformableGS, derives a static MedianGS proxy by temporal-median aggregation, and renders this proxy along the estimated camera path."
  - Metrics: "a continuous reconstruction profile covering apparent image motion, estimated trajectory behavior, MedianGS static rendering error, static-render flow agreement, and the gap between flexible and static fits."
  - Scale: "fair-format four-seed evaluation with 3,840 completed reconstructions from 12 open-weight model configurations and 80 GeCo-Eval static-scene prompts."
  - Finding: "visible motion, static rendering error, flow agreement, and flexible-vs-static behavior often disagree."
  - **UNVERIFIED**: model names and per-model numbers (https://arxiv.org/html/2606.24829 returned 404). Inferred from "open-weight": Hailuo/Kling/Veo are not included.

- **GeCo: A Differentiable Geometric Consistency Metric for Video Generation** — arXiv [2512.22274](https://arxiv.org/abs/2512.22274). "a geometry-grounded metric for jointly detecting geometric deformation and occlusion-inconsistency artifacts in static scenes", "fusing residual motion and depth priors", used "to systematically benchmark recent video generation models" and "as a training-free guidance loss". Model list and numbers not in abstract — **UNVERIFIED**. GeoT2V-Bench reuses its "GeCo-Eval" prompt set.

- **OrbitForge: Text-to-3D Scene Generation via Reconstruction-Anchored Video Synthesis** — arXiv [2606.24799](https://arxiv.org/abs/2606.24799). Converts "a single text-generated video into a canonical closed-orbit 3D Gaussian Splatting scene"; cameras from VGGT ("assigned cameras by an estimator ℰ", Appendix B.1). Motivation quote: "camera motion is difficult to control, view coverage is partial, and frames often contain inconsistencies across time." Numbers: azimuth span VideoMV 345.0° vs OrbitForge R1 359.0°; Q10 ImageReward 18.74±18.10 vs 16.79±16.10 (MedianGS-only 8.51±8.98); "all 300 OrbitForge prompts produced valid 361-view canonical orbits, with median 121 successful source cameras." No PSNR-vs-GT, no pose error, and the generator is only called "a frozen text-to-video model" (name not given). No failure-rate statement for raw videos.

- **View-Consistent Diffusion Representations for 3D-Consistent Video Generation** — arXiv [2511.18991](https://arxiv.org/abs/2511.18991). Evaluated "on camera controlled image-to-video, text-to-video, and multi-view generation models". Search snippet (not confirmed on the page): VGGT used to estimate cameras and initialize point clouds for generated videos. Numbers **UNVERIFIED**.

**Search-snippet only (not opened) — UNVERIFIED**

- JOG3R: Towards 3D-Consistent Video Generators — [2501.01409](https://arxiv.org/pdf/2501.01409); snippet: camera-pose metrics RRA@5° / RTA@5°.
- VideoGPA — [2601.23286](https://arxiv.org/pdf/2601.23286); GeoVideo — [2512.03453](https://arxiv.org/pdf/2512.03453); VideoWeave — [2606.14162](https://arxiv.org/pdf/2606.14162); Epipolar Geometry Improves Video Generation Models — [2510.21615](https://arxiv.org/pdf/2510.21615); Geometry Forcing — [2507.07982](https://arxiv.org/html/2507.07982v1); WorldScore — [2504.00983](https://arxiv.org/pdf/2504.00983). One snippet (attribution unclear among these) states the protocol "reconstructing each generated video with 3DGS, re-rendering it along the estimated camera trajectory, and computing PSNR, SSIM, LPIPS, and MSE against the generated frames."
- ArtifactWorld — [2604.12251](https://arxiv.org/pdf/2604.12251); FixAnything — [2608.23549](https://arxiv.org/html/2608.23549) (3DGS artifact repair via video priors, adjacent topic).

**Prior knowledge, not fetched this session (UNVERIFIED)**: "Sora Generates Videos with Stunning Geometrical Consistency" (arXiv 2402.17403, 2024) is the COLMAP-based ancestor of this evaluation style; MEt3R (arXiv 2501.06336, CVPR 2025) is a DUSt3R-based multi-view consistency metric.

## (2) Hailuo / MiniMax H3

- **No paper or report found that runs VGGT/DUSt3R/COLMAP/3DGS on Hailuo or H3 outputs.** GeoT2V-Bench (June 2026) covers open-weight models only and predates the H3 weight release; OrbitForge names no generator. Absence of evidence is the finding.
- **MiniMax-H3 model card** — https://huggingface.co/MiniMaxAI/MiniMax-H3 (opened):
  - "a 33B-parameter dense, single-stream Transformer, with approximately 13B parameters residing in AdaLN-related branches."
  - Modes: T2VA; FL2VA "Supports zero, one, or two input images"; Ref2VA (up to 9 images / 3 video clips / 3 audio clips).
  - Output 4–15 s, 24 FPS, "The shorter side is set to 768 pixels by default. 2K generation can be achieved with H3-Regenerate-2K"; aspect ratios 21:9…9:16; 32 kHz stereo audio.
  - **Camera control: none documented** (no orbit/arc/turntable/bracket commands, no numeric poses).
  - License: "MiniMax H3 Community License Agreement", with an "Application form (only for USA/EU/UK/South Korea)". BF16 only; SGLang example uses 4 GPUs; no VRAM spec; no quantitative evaluations on the card.
  - Release dates (search snippets, [MiniMax news](https://www.minimax.io/news/minimax-h3-open-source), [HF blog](https://huggingface.co/blog/ResterChed/minimax-h3-hailuo-3-0)): model 2026-07-31, weights 2026-08-03. Local note: the memory file records a 16 GB-VRAM local H3 run (peak 15.5/16 GB at 1344x768/20 steps), which the official card does not document.
- **Director models** — official page https://www.minimax.io/news/01-director mentions "pre-set camera settings" but does not enumerate them. Third-party pages ([getimg.ai](https://getimg.ai/blog/the-ultimate-guide-to-minimax-hailuo-ai-video-models), [minimax-ai.chat](https://minimax-ai.chat/models/minimax-hailuo-director-models/)) list "orbit" as a usable verb — not primary sources. Prior knowledge (UNVERIFIED): the official bracket vocabulary is Truck/Pan/Push in/Pull out/Pedestal/Tilt/Zoom/Shake/Tracking shot/Static shot, with no [Orbit] command.

## (3) First-and-last-frame between two known poses

- **GaussVid: Sparse-View Gaussian Splatting with 3D-Aware Video Diffusion Priors** — arXiv [2608.21849](https://arxiv.org/html/2608.21849) (opened).
  - Base: "we extend a first-to-last frame conditioned video model with 3D awareness" — Wan2.1-VACE. Poses via "Plücker Token Encoder, which encodes dense camera ray fields into geometric tokens"; "we condition on the camera poses themselves—which are _given_ directly…rather than estimated quantities."
  - Data: DL3DV (~5,000 train scenes, 500 eval clips at 560×1024) plus Zip-NeRF indoor with Octree-GS at n∈{6,9,12}.
  - DL3DV, vanilla 3DGS baseline 20.67 / 0.7034 / 0.3815 (PSNR/SSIM/LPIPS) → +GaussVid **22.74 / 0.7291 / 0.3599** ("+2.07 dB PSNR over baseline"); GSFIXER 22.35; 4DSloMo 21.54.
  - **Anchor ablation**: "No anchor (all corrupted): 21.90 dB", "First-only anchor: 22.11 dB", "Dual-anchor (Ours): 22.74 dB" — "+0.84 dB gain over the non-anchor variant"; i.e. +0.63 dB over first-frame-only. Caveat: the metric is downstream 3DGS quality, not a direct pose-recoverability measure.
  - Code: https://github.com/Xinhui-99/GaussVid; "License: CC BY 4.0" (paper license; weight license UNVERIFIED).
- **Stable Virtual Camera** README (opened): "any number of input views" — so two posed endpoints are a supported input; its few-view NVS numbers were not in the README (UNVERIFIED).
- H3's FL2VA is a two-endpoint model without pose input; pairing it with the GaussVid recipe would require post-hoc VGGT poses — no published evaluation of that.
- Prior knowledge, unverified here: ReconX (2408.16767), GEN3C (2503.03751) multi-view conditioning, Wan2.1-FLF2V-14B (Apache-2.0) as an open FLF base.

## (4) Open-weight camera-controllable I2V with numeric poses, 16–24 GB

Verified this session:

| Model | Source | Verified facts | Not verified |
|---|---|---|---|
| Stable Virtual Camera v1.0/v1.1 | https://github.com/Stability-AI/stable-virtual-camera | "1.3B", "576P", "any number of input views", "non-commercial license" (Q&A) | exact license name, VRAM, whether numeric poses are accepted via CLI (prior knowledge: yes, arbitrary trajectories; runs on 24 GB) |
| ReCamMaster-Wan2.1 | https://huggingface.co/KwaiVGI/ReCamMaster-Wan2.1 | license "apache-2.0"; "Camera-Controlled Generative Rendering from A Single Video" (video-to-video, needs a source clip; not single-image I2V) | base size (prior: Wan2.1-1.3B), VRAM, pose format (prior: extrinsics JSON + 10 presets) |
| MiniMax-H3 | HF card above | 33B, no camera control, geo-restricted license | — (not a fit for this item) |

Search-snippet only (UNVERIFIED license/VRAM): PostCam [2511.17185](https://arxiv.org/pdf/2511.17185) (camera-controllable novel-view video generation), TriMotion [GitHub](https://github.com/seunghyuns98/TriMotion) (ECCV 2026, "modality-agnostic camera control"), OmniDirector [2606.13432](https://arxiv.org/pdf/2606.13432), CamCloneMaster [2506.03140](https://arxiv.org/pdf/2506.03140) (reference-video control, not numeric), GimbalDiffusion [2512.09112](https://arxiv.org/pdf/2512.09112), LaVR [2601.14674](https://arxiv.org/pdf/2601.14674), WorldStereo [2603.02049](https://arxiv.org/pdf/2603.02049), Vista4D [2604.21915](https://arxiv.org/pdf/2604.21915), ReCamDriving [2512.03621](https://arxiv.org/pdf/2512.03621), VidCRAFT3 [2502.07531](https://arxiv.org/pdf/2502.07531). Wan 2.2 base: Apache-2.0, "5B model runs on 6-8GB of VRAM, while the 14B model needs 24GB or more" ([Thunder Compute](https://www.thundercompute.com/blog/best-open-source-ai-video-generation-models), secondary source).

Prior knowledge, not fetched (UNVERIFIED): Wan2.1-Fun-V1.1-1.3B-Control-Camera / Wan2.2-Fun-A14B-Control-Camera (Alibaba PAI, Apache-2.0, CameraCtrl-style extrinsics → Plücker; 1.3B fits ≤16 GB), Uni3C (2504.14899, Wan-14B, heavy), TrajectoryCrafter (2503.05638, CogVideoX-5B), GEN3C (2503.03751, NVIDIA Open Model License, >24 GB), Lyra (2509.19296), Aether (2503.18945, CogVideoX-5B, outputs poses + depth), Diffusion-as-Shader (2501.03847), EPiC (2505.21876), Voyager (2506.04225, ~60 GB).

## Unknowns / gaps

1. GeoT2V-Bench per-model table (which 12 configs; MedianGS render error values) — HTML 404; needs PDF.
2. GeCo's benchmarked model list and numbers.
3. VRAM and exact license text for Stable Virtual Camera and ReCamMaster (need GitHub README for the latter).
4. Whether any 2026 work evaluates Kling/Veo/Hailuo outputs with COLMAP/VGGT — none surfaced in 3 searches; not proven absent.
5. Wan-Fun Control-Camera / Uni3C / TrajectoryCrafter / GEN3C / Aether facts are from memory only.

Recommended next step if budget is extended: fetch the GeoT2V-Bench PDF (https://arxiv.org/pdf/2606.24829) for the model table, and the ReCamMaster and VideoX-Fun GitHub READMEs for VRAM.

## budget_used

16 calls total: 6 WebSearch + 10 WebFetch (one 404). Cap was ~15; the overrun was a single retry on the load-bearing GeoT2V-Bench paper. No files created or modified; no delegation.
