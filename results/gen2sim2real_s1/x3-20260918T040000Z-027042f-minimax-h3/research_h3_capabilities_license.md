# 调研报告 1（子代理，2026-09-18，原文照录）：MiniMax H3 输入形态、相机控制、Fun ControlNet、许可证、帧数/分辨率

来源约定：子代理打开过的页面在文中给 URL；标 UNVERIFIED 的项子代理没打开，本轮主线程也没有再核。主线程自行复核过的两项：节点源码无相机输入（`grep -in "camera|plucker|extrinsic|trajector|pose" E:\minimax-h3\ComfyUI\comfy_extras\nodes_minimax_h3.py` 为空）；许可证 §I.5 / §V.3 / §V.4 / §VI.4 行号（`scratchpad/LICENSE.txt` 行 10、41、42、48）。

---

# MiniMax H3 (Hailuo 3.0) — input modes, camera control, Fun ControlNet, license, frame/resolution limits

Bottom line: H3 has **no numeric camera/pose input anywhere** in the open-weight release, the ComfyUI nodes, or the Fun ControlNet Union. Camera is prompt-only, and for H3 specifically the official vocabulary is natural-language ("The camera pushes in with small amplitude at slow speed"), not the bracketed `[Pan left]` Director syntax (which the MiniMax API docs scope to Hailuo-2.3 / Hailuo-02 / T2V-01-Director). The license permits research use implicitly (general grant, no research clause) and disclaims rights over outputs, but **excludes the United States, EU, UK and South Korea outright** (§I.5, §II, §V.4) — see Q4.

---

## (1) Model variants and what each conditions on

**Conclusion.** Two open checkpoints. **FL2VA** = text → video+audio with 0/1/2 keyframes (covers T2VA, first-frame, last-frame, first-and-last). **Ref2VA** = text + reference images/videos/audio → video+audio. The 2K stage (H3-Regenerate-2K) and the context-rewriter (H3-Context-IR) are **not open-sourced**; the local model is 768p-only.

**Evidence.**
- Official README (https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/main/README.md, table rows):
  > `H3-Base-FL2VA | First-and-last-frame mode | Supports zero, one, or two input images. - No image input: Text-to-video mode - One image input: First-frame-to-video or last-frame-to-video generation - Two image inputs: First-and-last-frame-to-video generation`
  > `H3-Base-Ref2VA | Omni-reference mode | Supports multi-modal reference inputs: Images: ≤ 9 images; Videos: ≤ 3 clips; each clip must be 2–15 seconds long; total duration ≤ 15 seconds; Audio: ≤ 3 clips; each clip must be 2–15 seconds long; total duration ≤ 15 seconds; Mixed inputs: Maximum number of files across all input types is 12`
  > `MiniMax-H3 Base FL2VA | Text-to-Audio-Video (t2va), First/Last-Frame-to-Audio-Video (fl2va) | Text; optional first frame, last frame, or both | Video and audio | BF16`
  > `H3-Regenerate-2K ... Due to the complexity of the system, this module is not yet open-sourced. We will release it once it is ready.`
- Comfy-Org card (https://huggingface.co/Comfy-Org/MiniMax-H3): files `minimax_h3_fl2va_{bf16,int8_convrot,pruned_bf16,pruned_int8_convrot,pruned_fp8_scaled}`, same five for `ref2va`; LoRAs `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16`, `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16`, `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16`. The card itself does not describe conditioning.
- ComfyUI node source (https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy_extras/nodes_minimax_h3.py; identical local copy `E:\minimax-h3\ComfyUI\comfy_extras\nodes_minimax_h3.py`):
  - `MiniMaxH3ImageToVideo` docstring: `"t2va and fl2va: prompt (+ optional first/last keyframes) -> conditioning + AV latent."` Inputs: `clip, vae, prompt, width, height, length, first_frame (optional), last_frame (optional)`.
  - `MiniMaxH3ReferenceToVideo` docstring: `"ref2va: prompt + reference images/videos/audio -> conditioning + AV latent. References enter in fixed order: images, videos (with soundtracks), standalone audio, labeled as <Picture i>, <Video k>, <Audio j>."` Inputs: `ref_images, ref_videos, ref_video_audios, ref_audios` (autogrow) + `ref_image_size ("match"|"max")`.
  - `MiniMaxH3AddGuide` (local line 166/174): `"Anchor an image, a short clip, audio, or a clip with its soundtrack at any frame of a MiniMax H3 video. Chain several nodes to anchor several frames."` with `frame_idx` (negative = from end) — i.e. the FL2VA checkpoint also accepts keyframes/clips at arbitrary frame indices, not only first/last.

---

## (2) Camera control: numeric or prompt-only?

**Conclusion.** **Prompt-only.** Verified from source: none of the nine H3 nodes has any camera/pose/extrinsics/Plücker/trajectory input (local grep of the 631-line file for `camera|plucker|extrinsic|trajector` returns no input definitions; only `first_frame`, `last_frame`, `ref_*`, `control_video`, `mask`, `source_video`). The official H3 model card and README document no camera parameter. The official MiniMax H3 prompt guide defines a **natural-language** camera vocabulary with amplitude and speed modifiers; the bracketed `[…]` Director commands exist in the MiniMax API docs but are listed for **Hailuo-2.3 / Hailuo-02 / T2V-01-Director**, not H3.

**Evidence — H3 official camera vocabulary** (https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/main/skills/h3-prompt-writing/references/base-en.txt, §4.3 "Camera Motion: Motion Type + Amplitude + Speed"):
> Motion type: `Zoom In / Zoom Out`, `Push In / Pull Out`, `Pan Left / Pan Right`, `Truck Left / Truck Right`, `Tilt Up / Tilt Down`, `Pedestal Up / Pedestal Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `Shake Slightly / Shake Strongly`, `POV`, `Roll Clockwise / Roll Counterclockwise`
> Amplitude: `with small amplitude`, `with large amplitude` — Speed: `at slow speed`, `at fast speed`
> "Camera motion should be written as a natural English action within the shot, rather than stacked as separate labels at the end of a sentence: The camera pushes in with small amplitude at slow speed toward the folded letter in her hands."

Note: `Arc Shot` is the closest thing to "orbit"; there is no `[Orbit]` anywhere in official material. Multi-shot is expressed with `[Shot N]` markers and timestamps (`"[Shot 2] At 00:03.500, the camera cuts to..."`), which is the only bracket syntax in the H3 guide.

**Evidence — bracketed Director commands (official, but not H3)** (https://platform.minimax.io/docs/api-reference/video-generation-t2v): 15 commands `[Truck left] [Truck right] [Pan left] [Pan right] [Push in] [Pull out] [Pedestal up] [Pedestal down] [Tilt up] [Tilt down] [Zoom in] [Zoom out] [Shake] [Tracking shot] [Static shot]`; rule quoted: "Multiple commands inside one `[]` take effect simultaneously (e.g., `[Pan left,Pedestal up]`). Recommended max: 3." Applicable models per that page: `MiniMax-Hailuo-2.3`, `MiniMax-Hailuo-02`, `T2V-01-Director`. The H3 API endpoint is a different route (`/video-generation-v2-create`, linked from the README) which I did not fetch — whether the hosted H3 API also honors `[…]` commands is **UNVERIFIED**.

**Secondary (not primary):** community "Director" custom node installed locally (`E:\minimax-h3\ComfyUI\custom_nodes\ComfyUI_MiniMaxH3_Director\README.md`, repo AIMixer/ComfyUI_MiniMaxH3_Director) is a multi-segment timeline UI over the official nodes — it adds no camera inputs either ("底层走官方 `MiniMaxH3ImageToVideo` / `MiniMaxH3ReferenceToVideo`").

---

## (3) Fun ControlNet Union — accepted control signals

**Conclusion.** Structural video controls only: **Canny, Depth, HED, MLSD, Pose** as a control *video*, plus **mask-based video inpainting**. **No camera signal.**

**Evidence.**
- https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union: handles "Canny, Depth, HED, MLSD or Pose control videos, and also runs video inpainting"; "frame count snaps down to the largest `17 * n + 5`", "capped at 15 seconds", "fixed 24 fps"; licensed "under the MiniMax H3 Community License Agreement"; code at https://github.com/aigc-apps/VideoX-Fun. The card mentions no camera/pose-of-camera/extrinsics/trajectory control.
- ComfyUI `MiniMaxH3FunControlNetApply` inputs (source above): `model, model_patch, vae, strength, start_percent, end_percent, control_video (optional), mask (optional), source_video (optional)`; docstring `"Apply a MiniMax H3 Fun ControlNet to a text-to-video model as a model patch."` Implementation (local lines 151–170) builds the hint as `cat([control_latent, visibility_latent, masked_source_latent])` — pure pixel-space control, no pose tensor path.
- Which base checkpoint it attaches to (FL2VA vs Ref2VA): card says "MiniMax-H3, a text-to-video diffusion transformer"; node docstring says "text-to-video model". FL2VA is implied; **UNVERIFIED** whether it also loads on Ref2VA.

---

## (4) License

**Name.** "MiniMax H3 COMMUNITY LICENSE AGREEMENT" (https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/LICENSE; 17,604 bytes; local copy in the session scratchpad `LICENSE.txt`).

**Research/academic use.** No research-specific clause exists (`grep -c -i 'research|academic|non-commercial'` → 0). Research use falls under the general grant, §II: "Solely within the Applicable Territory, we grant you a non-exclusive, non-transferable, royalty-free, limited license to use, reproduce, distribute, create derivative works (including Model Derivatives), and modify the Materials in accordance with the terms of this Agreement and the Acceptable Use Policy".

**Outputs → downstream assets.** Permitted, with one carve-out:
- §VI.4: "MiniMax claims no rights over the Outputs you generate. You and your users are entirely responsible for the Outputs and any subsequent use thereof."
- §I.11: "For the avoidance of doubt, Outputs are not deemed Model Derivatives."
- Carve-out §V.3: "You may not use the MiniMax H3 Works or any of their Outputs or results to improve any other artificial intelligence model (other than MiniMax H3 or its Model Derivatives)." — i.e. generated video as a *dataset for training another model* is prohibited; use as visual/animation assets is not restricted.

**Territory exclusions.**
- §I.5: "'Excluded Territories' means the European Union, the United Kingdom, the Republic of Korea and the United States of America."
- §I.3: "'Applicable Territory' means worldwide, excluding the Excluded Territories."
- §V.4: "You may not use, reproduce, modify, distribute, or display the MiniMax H3 Works or any of their Outputs or results outside the Applicable Territory. Any such use outside the Applicable Territory is not authorized by this Agreement."
- §II ¶2: "should any person in such Excluded Territories be interested in deploying our models, you are welcome to contact us about obtaining a license, which will be granted based on robust controls and guardrails".

**Commercial thresholds / attribution.** §IV.1: separate written authorization "if your commercial products and services generate more than 20 million US dollars ... in yearly revenue"; §IV.2: "You shall prominently display 'MiniMax H3' on the user interface of commercial product or service". §III.4 NOTICE text: "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved."

**§V.5 moderation/audit obligation (verbatim, applies when you expose generation to any third party — e.g. the local gateway on port 8080).**
> "If you provide or make available to any Third Party a product, service, or Hosted Service that permits the generation of Outputs using MiniMax H3 or any Model Derivative, you must, before making that product or service available and throughout its operation, implement, maintain, test, and periodically review reasonable and proportionate technical and organizational safeguards designed to prevent and mitigate access, uses, and Outputs that violate this Section V or Exhibit A, including uses or Outputs that infringe, misappropriate, or otherwise violate any Third Party's intellectual-property or other rights. You must not knowingly disable, materially weaken, or permit the circumvention of those safeguards. You must maintain a reasonably accessible mechanism for reporting suspected violations. Upon receiving a good-faith report or otherwise obtaining actual knowledge of a violation, you must promptly investigate and take reasonable steps within your control to stop or mitigate the violation, including removing or disabling access to offending content or services and suspending or terminating repeat violators where appropriate. You are responsible for implementing and enforcing these requirements with respect to your products, services, systems, users, and downstream recipients."

Related: §V.2 requires binding each downstream user to terms "at least as protective"; Exhibit A (Acceptable Use Policy) has 20 numbered prohibitions, incl. item 5 "Use to circumvent or bypass any safety guardrails or safeguards we have implemented"; §VIII.2 termination requires deleting all copies and notifying downstream recipients.

---

## (5) Training frame range and native resolution

**Conclusion.** Frame grid is `17k + 5` at 24 fps; **trained range ≈ 124–362 frames (≈5.2–15.1 s)**; native output is **shorter side 768 px**, ComfyUI caps at **768×1344 pixels**; official spec says 4–15 s. 2K only via the closed H3-Regenerate-2K API.

**Evidence.**
- ComfyUI node tooltip (local line 104/130/265, same in GitHub master): `"Frame count at 24 fps, snapped up to the model's 17k+5 grid (124 = ~5s; trained range is ~124-362, longer is untested)"`; `length` input `default=124, min=5, max=3600, step=17`. Constants: `BASE_SHORT_EDGE = 768`, `MAX_PIXELS = 768 * 1344`, `CANVAS_MULTIPLE = 32`, `REF_IMAGE_SHORT_EDGE = 2048`, `FPS = 24`, `AUDIO_LATENT_FPS = 40`. Latent mapping `video_latent_t = ((frames-5)//17)*5 + 2`.
- Official README table: `Output duration | 4–15 seconds`, `Output frame rate | 24 FPS`, `Output resolution | ... The shorter side is set to 768 pixels by default. 2K generation can be achieved with H3-Regenerate-2K`; "H3-Base: Generates audio and video based on the H3-Context-IR output, producing results at 768p resolution."
- Note the "124–362" phrasing is ComfyUI's ("~", "trained range") — MiniMax's own documents state only the 4–15 s output spec (4 s = 96 frames, which is below 124). Which is the true lower bound of the training distribution is **UNVERIFIED**; 124 is the smallest grid point ≥ 5 s.

---

## Unknowns / UNVERIFIED
- Whether the hosted H3 API (`/video-generation-v2-create`) accepts bracketed `[…]` Director commands — not fetched.
- Whether Fun ControlNet Union loads on Ref2VA as well as FL2VA.
- The official technical report is "coming soon" per the blog (https://www.minimax.io/blog/minimax-h3); no paper with training-data frame statistics exists yet.
- The hailuoai.video knowledge page fetched (ai-camera-movements-pan-tilt-zoom-guide) is official marketing content and contains no command list.

## Conflicts between sources
- Frame lower bound: ComfyUI "~124" vs MiniMax "4 seconds" (=96 frames). Both are official in their own scope (node default vs product spec).
- Search-result summaries claimed "No camera control inputs are supported" as if quoted from the model card; the card simply does not mention camera control. Reported as absence-of-documentation plus verified absence in node source, not as an explicit MiniMax statement.
- The pre-release blog spoke of "motion reference" as a task; the open checkpoints expose motion only through Ref2VA video references and AddGuide clip anchoring, not a dedicated motion/camera input.

## Budget used
13 web calls: WebFetch ×8 (Comfy-Org HF card, ComfyUI node source, MiniMaxAI HF card, LICENSE, alibaba-pai card, minimax.io blog, hailuoai.video guide, platform.minimax.io T2V API doc), WebSearch ×4, curl ×3 (LICENSE raw, MiniMax GitHub README, base-en.txt prompt guide). Local reads of `E:\minimax-h3` were free. No files modified.
