# x3 — 探索轨 3：本地 MiniMax H3 进管线——首尾帧填充已知位姿轨道的烟测、能力边界与许可证调研、落地位置

- 回合：`x3-20260918T040000Z-027042f-minimax-h3`
- 触发：用户已在本机部署 MiniMax H3（Hailuo 3.0，`E:\minimax-h3`：ComfyUI 0.36 @127.0.0.1:8188 + FastAPI 网关 @127.0.0.1:8080，RTX 4070 Ti SUPER 16 GB），要求把它接进 Gen2Sim2Real 管线并更新落地计划
- 基线：main `027042f`（本地，未推）；x1 的实验架子原样复用（`x1-20260917T030000Z-83935ad-video-orbit/scripts/`）
- 计划条目：`GEN2SIM2REAL_落地计划_2026-09-14.md` §1.3 前提 2、W6 第 4 条、探索轨、D3、风险 10/11
- 状态：**烟测做完、调研做完、计划已改；H3 的落地位置定了三处，其中两处被许可证 §V.3 卡住，等 D3b**

## 0. 结论

1. **「视频模型不给位姿」在 H3 上仍然成立（节点源码里没有任何相机/位姿输入），但它不再是障碍：位姿可以由我们自己的渲染给定，模型只负责填充。** 把 G01 在方位 45° 与 135° 的两张 MuJoCo 渲染（位姿精确）作首尾帧交给 H3 flf2v，提示词只说「相机绕四分之一圈」：39 帧、39 s 出片。抽出的 16 帧逐帧对**各自目标位姿的渲染**是 **33.9–37.8 dB**，全部高于相邻 6° 位姿渲染之间的 32.0–33.4 dB——即每一帧离自己的目标位姿不到一个 6° 步长；**16 帧里 15 帧的最近位姿就是自己的目标**（f9 落到 gt10，差 0.2 dB）。中间帧对输入帧 30.2/29.9/30.4 dB，与「正确位姿的渲染对输入帧」30.1/29.7/30.0 只差 0.1–0.4 dB：帧移动的量正好是真轨道移动的量（§2.2）。
2. **VGGT 在 H3 帧上恢复的轨道角 33.1/63.0/92.9° 对目标 30/60/90°，旋转误差均值 3.27°、最大 5.33°，相机中心 9.4/16.0 mm**；同架子上 x1 的 MotionPro 是 5.32°/11.28°、10.7/29.1 mm、末端 101.2°，而 VGGT 对干净渲染自身的底噪是 1.47°/2.74°、3.6/9.2 mm。H3 帧的误差约为底噪的 2 倍，MotionPro 是 3–8 倍（§2.3）。
3. **限度要说清**：一个物体（近圆柱罐头，标签是唯一的方位线索——最容易的轨道）、一个 seed、512×320（低于原生 768p）、39 帧（低于训练区间 ~124 帧的下沿）、turbo 4 步 + teacache 快路径。没有跑 gsplat 拟合——x1 已证明 16 视角单高度 ≤90° 轨道即使完美渲染也只到 32.18 dB，拟合不是信息量最大的下一步；下一步是 360° 多锚/ControlNet（§4）。
4. **H3 在管线里的三个位置**（§3）：(a) W6 第 4 条文本入口的图像生成器（T2V 转台镜头 → 抽帧 → TRELLIS.2），不再是新的外部依赖；(b) 生成 mesh 的外观来源——按已知位姿渲染整圈轨道，用 Fun ControlNet Union（Depth/Canny，权重已在盘上）或 FL2V+AddGuide 多锚让 H3 「上色」，位姿由构造给定，再进 x1 架子拟合 gsplat；(c) 资产预览/演示视频，不进训练。
5. **许可证是真正的门**（§5）：MiniMax H3 Community License §V.3 原文「You may not use the MiniMax H3 Works or any of their Outputs or results to improve any other artificial intelligence model」。(a)(b) 产出的资产若进 W8 的策略后训练，就是用 Outputs 改进另一个 AI 模型，**按条文不允许**；只用于评测侧资产、预览、探索实验则不触碰。这是 D3 之外的一条新裁决（D3b），由用户定。地域排除（§I.5 列了美国等四地）用户已确认不适用于本机（`E:\minimax-h3\HANDOFF.md:44`），本轮照此记录，不复议。
6. **文献侧**：没有任何已发表工作对 Hailuo/H3 输出做过 VGGT/COLMAP/3DGS 一致性评测（子代理三次检索），本轮是第一方证据。同形状的已发表结果是 GaussVid（arXiv 2608.21849）：给定位姿的首尾双锚比只锚首帧的下游 3DGS 高 0.63 dB、比无锚高 0.84 dB；GeoT2V-Bench（arXiv 2606.24829）用 VGGT → DeformableGS → 静态代理重渲染作 T2V 一致性基准，只测开源权重、不含 H3。

## 1. 本地部署事实（读 `E:\minimax-h3\HANDOFF.md`、`DEPLOY_PLAN.md`、`RESULTS.md`、ComfyUI `objinfo.json` 与 `comfy_extras/nodes_minimax_h3.py`）

| 项 | 值 | 指针 |
|---|---|---|
| 服务 | ComfyUI 0.36 @127.0.0.1:8188（无鉴权，只绑本机）；FastAPI 网关 @127.0.0.1:8080（API key、SQLite 队列、审核钩子 + `logs\audit.jsonl`）；Cloudflare 快速隧道（地址每次重启都变） | `HANDOFF.md:6-11` |
| 网关模式 | `t2v / i2v / flf2v / r2v`；素材先 `POST /v1/assets` 换 `asset_id`；帧数吸附到 17k+5、≤362；下载链接 `/v1/files/{token}` 不需要 Authorization | `server\README.md`；`HANDOFF.md:38` |
| 权重 | `minimax_h3_{fl2va,ref2va}_pruned_int8_convrot`、fl2v turbo 4/8 步 LoRA、ref2v turbo 4 步、FastVideo 8 步；**Fun ControlNet Union `model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors` 2.30 GB 已在盘上（09-17 23:22）** | `ls E:\minimax-h3\ComfyUI\models\{diffusion_models,loras,model_patches}` |
| 耗时 | 1344×768/124 帧：基础 499 s，turbo+teacache 136 s；本轮 512×320/39 帧 flf2v turbo+teacache **39 s**（含排队） | `RESULTS.md`；`data/h3_job_meta.json` |
| 节点 | `MiniMaxH3ImageToVideo(clip, vae, prompt, width, height, length, first_frame?, last_frame?)`；`MiniMaxH3AddGuide(..., frame_idx, image?/audio?)` 把图像/片段锚在任意帧、可链式；`MiniMaxH3FunControlNetApply(model, model_patch, vae, strength, start/end_percent, control_video?, mask?, source_video?)`；`ModelPatchLoader` | `nodes_minimax_h3.py:131-132,183,586-591` |
| 相机/位姿输入 | **无**：`grep -in "camera|plucker|extrinsic|trajector|pose" nodes_minimax_h3.py` 为空（本轮自己复核，与子代理一致） | 同上 |
| 密钥 | 本轮新发 `gen2sim-research`（key_id `1cdb27d694ef`），明文只在会话 scratchpad `h3/.key`，不入库 | `python -m h3serve.cli keys create` |

## 2. 烟测：首尾帧填充已知位姿轨道（`scripts/h3_smoke.py` → `scripts/score_h3_on_box.sh`）

### 2.1 设置

- 输入：x1 归档的 G01 90° 世界 z 轴轨道（16 个目标位姿 `poses_g90.json`，等角距 6°），取第 0 与第 15 帧的 MuJoCo 渲染（512×320，黑底）作 `first_frame`/`last_frame`；提示词描述「番茄酱罐、相机匀速绕四分之一圈、罐不动」（`h3_smoke.py:31-34`）。
- 作业：`{"mode":"flf2v","width":512,"height":320,"length":39,"accel":"turbo_teacache","seed":12345}`，job `57a185575a9447ea`，39.1 s 成功；解码 39 帧，等间隔抽 16 帧（索引 `[0,3,5,8,…,38]`）写成 x1 布局。
- 打分（box `lxc`，`motionpro2` 环境）：`x1_vggt.py --tag h3fl90` 对归档位姿；逐帧 PSNR 对「同位姿渲染」与「输入帧」；对照组 = x1 的 MotionPro g90（同物体、同位姿、同架子）。
- 底线（`scripts/gt_floor.py`，本机 ComfyUI venv 跑）：渲染对渲染的 PSNR——相邻 6° 32.0–33.4 dB，12° 30.9–31.6，对第 0 帧在 30/60/90° 处 30.1/29.7/30.0。

### 2.2 帧级保真（`data/psnr_h3fl90_vs_g90.json`、`data/nearest_target_h3fl90.json`）

| | f0 | f5 | f10 | f15 |
|---|---|---|---|---|
| **H3 对同位姿渲染** | **37.8** | **35.8** | **36.5** | **37.0** |
| MotionPro g90 对同位姿渲染 | 29.8 | 28.4 | 27.0 | 26.1 |
| H3 对输入帧 | 37.8 | 30.2 | 29.9 | 30.4 |
| 正确位姿渲染对输入帧（底线） | — | 30.1 | 29.7 | 30.0 |
| MotionPro g90 对输入帧 | 29.8 | 26.9 | 26.5 | 26.1 |

逐帧：H3 对自身目标 33.9–37.8 dB，每一帧都高于相邻 6° 渲染之间的 32.0–33.4 dB；`argmax_j PSNR(h3[i], gt[j])` 有 15/16 落在 j=i，唯一的例外 f9→gt10 差 0.2 dB。首尾帧对给定图 37.79/37.01 dB（模型确实锚住了两端，没有「重画」）。

读法：MotionPro 的中间帧「对输入帧」与「对目标渲染」几乎一样（26.9 vs 28.4）——它在做输入图的形变；H3 的中间帧对目标渲染比对输入帧高 5.6–6.6 dB，且「对输入帧」的数与真轨道一致到 0.4 dB 内——它在做轨道上的新视角。黑底会抬高绝对 PSNR，但表内所有比较同底，相对结论不受影响。

### 2.3 VGGT 位姿恢复（`data/vggt_h3fl90.json`；世界系 = 第 0 帧，单尺度对齐）

| 输入 | 旋转误差 mean / max | 相机中心 mean / max | 轨道角估计 f5/f10/f15 vs 30/60/90 |
|---|---|---|---|
| 同位姿渲染（VGGT 底噪） | 1.47° / 2.74° | 3.6 / 9.2 mm | 30.7 / 61.7 / 92.2 |
| **H3 flf2v 生成** | **3.27° / 5.33°** | **9.4 / 16.0 mm** | **33.1 / 63.0 / 92.9** |
| MotionPro g90 生成（x1） | 5.32° / 11.28° | 10.7 / 29.1 mm | 33.6 / 66.8 / **101.2** |

H3 帧上旋转误差也随帧号增长（0→5.3°），但末端收回到 3.8°、轨道角 92.9°（MotionPro 冲到 101.2°）；相机中心误差后半段 14–16 mm，是 VGGT 对这批帧的估计噪声，与帧级 37 dB 的末帧不矛盾。x1 的结论「VGGT 对生成帧不鲁棒」要收窄为「对**形变型**生成帧不鲁棒」；对 H3 这批帧它可用，但仍不该拿它估的位姿去训练——位姿本来就是我们给的。

### 2.4 没做的

- gsplat 受控拟合（x1 `x1_fit.py`）：16 视角 ≤90° 单高度轨道的上限 32.18 dB 已由 x1 用完美渲染量出，拟合只会重复那个上限；有意义的拟合要等 360° 覆盖（§4）。
- 多 seed、原生 768p、124 帧、非 turbo 路径、第二个物体（非旋转对称的盒/碗）——每一项都可能把 §2.2 的数拉低，本轮没测。

## 3. H3 在管线里的位置（对照 §1.2 三张脸 + 三条管线）

| 位置 | 做什么 | 位姿从哪来 | 状态 | 许可证 |
|---|---|---|---|---|
| **(a) W6 第 4 条 · 文本入口** | 一句话 → H3 T2V 124 帧 768p 转台镜头 → 抽 4–9 帧 → TRELLIS.2 图像条件 → mesh+PBR → S2 物理化 | 不需要（TRELLIS.2 不要位姿） | 路线定了，未运行；TRELLIS.2 多图条件的接口要查（`stage1b_texturing.py` 现在是单图） | 产出资产进策略训练即触 §V.3 |
| **(b) 探索轨 · 生成 mesh 的外观** | 按已知位姿渲染整圈（两环、≥64 视角）灰模/粗纹理 → H3 Fun ControlNet（Depth/Canny `control_video`）或 FL2V+`AddGuide` 每 k 帧锚一张渲染 → 逐帧都在已知位姿 → x1 架子拟合 gsplat，对 dense300 37.16 / frozen72 35.43 | 由构造给定 | ControlNet 权重在盘上；网关没有 control 模式，要加或直连 8188 | 同上 |
| **(c) 预览/演示** | 资产转台、任务场景演示视频（`Check/` 素材） | 不需要 | 随时可做 | 不触碰 |
| 不做 | 用 H3 替换已有 mesh 的渲染面（我们本来就能在任意位姿渲染，多此一举）；用 VGGT 估的位姿训练 | — | — | — |

x1 「换对象级多视角扩散模型，不要再试相机控制 I2V」的建议在 (b) 上被绕开了：不是相机控制，是**内容控制**——相机由我们定，模型只在给定的深度/边缘/锚帧里填颜色。

**接入拓扑**：H3 留在 Windows 主机（网关 127.0.0.1:8080，密钥、配额、审核、审计都在网关里，满足 §V.5）；渲染、VGGT、gsplat 留在 box；帧走 scp（16 帧几 MB，124 帧 768p ~100 MB）。不经隧道（地址不稳、无必要）。(b) 需要的 ControlNet 路径建议做成网关的 `mode: "control"`（`graph.py` 加一张图：`ModelPatchLoader → MiniMaxH3FunControlNetApply(control_video=…)`），而不是绕过网关直连 8188——绕过就绕过了审计日志。

## 4. 下一步实验（(b) 的证伪条件先写死）

1. 对象：G01（TRELLIS.2 生成罐）与一件非旋转对称的 hope 家族资产（例如盒 A01）。
2. 驱动：dense300 的位姿子集——两环 × 32 视角 = 64 帧 → 补到 124 帧（17k+5）的匀速轨道；渲染灰模深度图作 `control_video`（Depth），另一臂用 TRELLIS.2 粗纹理渲染 + AddGuide 每 16 帧锚一张。
3. 判据（任一不过即弃）：逐帧对同位姿渲染的「最近目标 = 自身」≥ 14/16 抽样帧；VGGT 旋转误差均值 ≤ 2× 渲染底噪；受控 gsplat 在冻结 32 测试视角上 ≥ 35.4 dB（frozen72 水平），floater ≤ 0.05。
4. 成本：每段 124 帧 768p turbo 136 s；两对象 × 两臂 × 3 seed ≈ 30 min 生成 + box 拟合 6 × 2000 iters。
5. 前置：D3b（§5）——若裁决为「H3 输出不进训练资产」，(b) 仍值得做，但产物只标 `evaluation_only`，不进 W8。

## 5. 许可证（`research_h3_capabilities_license.md` §4；原文本地副本 `scratchpad/LICENSE.txt`，来源 https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/LICENSE，本轮 grep 复核行号）

| 条款 | 原文（节） | 对本项目 |
|---|---|---|
| §II 授权 | non-exclusive … license to use, reproduce, distribute, create derivative works, and modify the Materials（行 22） | 研究使用在一般授权内；没有单独的学术条款 |
| §VI.4 | MiniMax claims no rights over the Outputs you generate（行 48） | 输出归我们 |
| **§V.3** | **You may not use the MiniMax H3 Works or any of their Outputs or results to improve any other artificial intelligence model**（行 41） | **(a)(b) 的资产若进策略后训练即违反**；评测/预览/探索不触碰 |
| §I.11(iii) | Model Derivatives 含「transferring … Outputs of MiniMax H3 … to another model」（行 16） | 用 H3 输出训出的策略可能被归为 Model Derivative，须带本许可证 |
| §I.5 / §V.4 | Excluded Territories = EU, UK, Korea, USA；不得在排除地域 use … or display Outputs（行 10、42） | 用户已确认不适用于本机（`HANDOFF.md:44`），照录 |
| §V.5 | 向第三方提供生成服务须有审核、举报、处置机制 | 网关的 `moderation.py` + `audit.jsonl` 已满足，不要关（`HANDOFF.md:43`） |
| §IV | 年营收 > 2000 万美元须另签；商业界面须标「MiniMax H3」 | 学术用不触碰 |

**D3b（待用户裁决）**：H3 输出能不能进训练资产。三个选项——① 不进：H3 只做 (c) 与探索实验、评测侧资产；训练侧资产的视频/图像生成改用 Apache-2.0 模型（Wan2.2 FLF2V/Fun-Control 系，子代理只核到 Wan 2.2 基座 Apache-2.0 与 5B/14B 显存量级，Fun-Control 的相机条件未核）；② 向 MiniMax 申请许可（README 有 US/EU/UK/KR 申请表）；③ 按学术用途照做并接受条款风险。**推荐 ①**：它不改变 (b) 实验的价值（实验回答的是「已知位姿填充能不能训出渲染面」，答案对换模型也成立），只改变产物标签。

## 6. 调研（两个子代理，报告全文在本目录 `research_*.md`；本轮自行复核的项标 ✓）

- H3 输入形态：FL2VA（0/1/2 张图）、Ref2VA（≤9 图/≤3 视频/≤3 音频，合计 ≤12）；2K 阶段与上下文重写器未开源；帧网格 17k+5、训练区间 ~124–362 帧、短边 768、24 fps。✓ 节点源码常量。
- 相机控制：**只有提示词**（官方词表 Zoom/Push/Pan/Truck/Tilt/Pedestal/Arc Shot/Tracking/Static/Roll + 幅度 + 速度）；方括号 Director 指令官方文档只列给 Hailuo-2.3/02/T2V-01-Director，H3 托管 API 是否吃方括号未核。✓ 节点源码无相机输入。
- Fun ControlNet Union：Canny/Depth/HED/MLSD/Pose 控制视频 + mask 修补；帧数 17n+5、≤15 s、24 fps；许可证同 H3 Community License；挂在 Ref2VA 上是否可行未核。✓ 权重文件在盘上。
- 文献：GeoT2V-Bench 2606.24829（VGGT → DeformableGS → MedianGS 代理 → 重渲染误差；12 个开源配置、3840 次重建；逐模型表未打开）；GeCo 2512.22274（几何一致性指标）；OrbitForge 2606.24799（VGGT 给生成视频定位姿再做闭环轨道 3DGS，只报覆盖不报 PSNR）；**GaussVid 2608.21849**（Wan2.1-VACE + Plücker 给定位姿的首尾锚：DL3DV 无锚 21.90 / 首锚 22.11 / 双锚 22.74 dB）；Stable Virtual Camera（1.3B、576p、任意输入视角数、非商用）与 ReCamMaster-Wan2.1（Apache-2.0，视频到视频）是核到的两个开源数值位姿模型，显存未核。对 Hailuo/H3 的 3D 一致性评测：**未找到**。
- 子代理预算：13 + 16 次网络调用；标 UNVERIFIED 的项本轮没有再核，进计划时都标了。

## 7. 产物

- `data/vggt_h3fl90.json`、`data/psnr_h3fl90_vs_g90.json`、`data/nearest_target_h3fl90.json`、`data/poses_h3fl90.json`（16 目标位姿，注明只有两端是条件）、`data/h3_job_meta.json`（去掉下载 token）、`data/sheet_h3_vs_motionpro_vs_render.png`（三列：H3 / MotionPro / 目标位姿渲染，f0/5/10/15）。
- `scripts/h3_smoke.py`（网关提交 + 抽帧 + 端点 PSNR）、`scripts/score_h3_on_box.sh`（box 上复用 x1 架子）、`scripts/gt_floor.py`（渲染对渲染底线与最近目标表）。
- box：`/root/x1_video/gen/h3fl90/`；本机 scratchpad：`h3/out_fl90/h3_fl90.mp4` 与全部 39 帧（不入库）。
- `Check/10_minimax_h3/`（E 盘）：对照表与 mp4。

## 8. 坑

- Windows Git Bash 会把 `/home/admin/...` 改写成 `C:/Program Files/Git/home/...`（MSYS 路径转换）；调 `wsl.exe` 跑 WSL 内路径要走 PowerShell，或把脚本写进 `\\wsl$\...` 再 `bash -l /home/...`。
- 通过 `wsl.exe -- bash -lc '...'` 传的一行命令里 `$VAR` 会被外层吃掉（变量空、`dirname` 报 missing operand）；多于一行的逻辑一律落成脚本文件。
- WSL 的 python3 没有 numpy/PIL；本机能用的是 `E:\minimax-h3\ComfyUI\.venv\Scripts\python.exe`（含 PyAV）。
- 网关 job JSON 里的 `video_url` 带下载 token，本身就是凭证——入库前剥掉。
- 会话摘要曾记 ControlNet 权重「未下载」，实际 09-17 23:22 已在盘上；以 `ls models/model_patches` 为准。
