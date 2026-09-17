# x1 — 探索轨 1：视频生成作渲染面来源（MotionPro 单图 → ≤90° 轨道 → gsplat，对照 dense300；VGGT 对生成视频的鲁棒性）

- 回合：`x1-20260917T030000Z-83935ad-video-orbit`
- 计划条目：`GEN2SIM2REAL_落地计划_2026-09-14.md` 探索轨「视频生成作渲染面来源：MotionPro/GEN3C 生成 ≤90° orbit，用生成时目标位姿训 gsplat，与 dense300 比；VGGT 等对生成视频的鲁棒性调研标 needs experiment」
- 基线：main `83935ad`。脚本与证据在本目录 `scripts/`、`data/`；box 工作区 `/root/x1_video/`（环境 `motionpro2`，权重 `/root/x1_video/ckpt/MotionPro-gs_16k.pt`）；验收材料 `check/08_video_orbit/`（仓库外）。
- 状态：**条目做完，结论为否**。两个「needs experiment」都有数字了。没有上线任何东西。

## 0. 结论

1. **MotionPro 这类光流驱动的 I2V 不能当渲染面来源。** 同一受控 fit（`w5_s3_fit.fit` 的初始化/优化器/冻结 32 测试视角、2000 iters）下，用它生成的 16 帧训出的 gsplat 在测试集上 **27.3–28.3 dB**（四种设置），dense300 是 37.16 dB，frozen72 是 35.43 dB。机制看图就明白（`check/08_video_orbit/orbit_g90_sheet.png`）：目标位姿转到 90° 时 MuJoCo 渲染里标签已换到另一面，生成帧还是输入那片标签，只是把罐子整体剪切歪斜去凑光流——**它在做图像域形变，不合成新内容**。定量印证：生成第 i 帧与「同位姿渲染」的 PSNR 和与「输入帧」的 PSNR 一样低（g90 第 15 帧 26.1 vs 26.1 dB）。
2. **上限先于生成器就把这条路封了一半。** 同 16 个目标位姿的**完美渲染**训出来只有 32.18 dB：轨道覆盖的方位弧内 35.92（≈frozen72），弧外 23.73。一圈 ≤90° 的单高度轨道，不管谁生成，都替代不了 dense300；条目的前提（≤90°）本身就不够。
3. **VGGT 对干净渲染可用，对这类生成视频不鲁棒。** 16 张渲染：旋转误差均值 0.9–1.5°、相机中心 1.0–3.6 mm，恢复的轨道角 30.7/61.7/92.2° 对 30/60/90°。16 张生成帧：5.3–11.6°、8.8–47.7 mm，轨道角**高估 12–70%**（30° 目标估出 42.7°/50.4°）——它把剪切形变读成了更大的相机运动。「needs experiment」→ 已测：不鲁棒。
4. **GEN3C 本轮不做**：Cosmos-Predict1 7B，README 写「全卸载后峰值 ~43 GB」，单卡 3090 24 GB 装不下（权重 27 GB 在镜像上不门控，以后有 A100/H100 可回头）。
5. **如果探索轨还要继续，换对象级多视角扩散模型，不要再试相机控制 I2V。** 本轮的实验架子（目标位姿归档 → 同位姿 GT 渲染对照 → VGGT → 受控 fit）可以原样复用；换模型只需替换 `x1_motionpro_orbit.py` 的生成段。候选按许可证与显存：Zero123++（Apache-2.0）、SV3D（非商用研究许可，D3 允许）。但要先想清楚用途：对**生成资产**，TRELLIS.2 已经给了带贴图的网格，dense300 就是免费的；视频/多视角生成只对**真实照片**（没有网格）才有意义。

## 1. 选型（装之前定的三个事实）

| 候选 | 事实 | 指针 | 决定 |
|---|---|---|---|
| GEN3C | Cosmos-Predict1 7B；README「全卸载后峰值 ~43 GB」；`nvidia/GEN3C-Cosmos-7B/model.pt` 26.96 GB，镜像上不门控 | `raw.githubusercontent.com/nv-tlabs/GEN3C/main/README.md` 第 142–155 行；`hf-mirror.com/api/models/nvidia/GEN3C-Cosmos-7B` | 本轮不做 |
| MotionPro | SVD 微调的完整权重 `MotionPro-gs_16k.pt` 6.35 GB（不门控）；320×512、16 帧、EulerEDM 25 步；纯相机控制 = 由目标位姿 + 深度算稠密光流再稀疏化（随机 8×8 块保留 15%），`motion_bucket_id` 恒 17 | `vtdm/motionpro_net.py:73-74,211,215`；`tools/camera.py` `Warper.get_traj_from_camera_pose`、`process_into_sparse`、`rotate()` 162–176 | 先做 |
| VGGT | `facebook/VGGT-1B` 4.68 GB，不门控，`pip install -e vggt` | `hf-mirror.com/api/models/facebook/VGGT-1B` | 位姿恢复实验 |

MotionPro 的相机运动全是**显式 w2c 位姿**（帧 0 单位阵，OpenCV 轴），`rotate()` 的平移 `[d·sinθ, 0, d−d·cosθ]` 让相机绕光轴上深度 d 的点转（`tools/camera.py:175`）。所以「生成时目标位姿」不是估出来的，是我们喂给它的——正好能精确归档。

## 2. 实验设计

- **输入**：G01 的 S3 训练视角 `cam027`（`train_polar60_az45`，r 0.3163 m、fovy 45°、512×512、黑底），中心裁成 512×320 → 焦距不变 618.04 px、主点居中。用 G01 自己的渲染而不是 LIBERO 基准罐的照片，是为了目标位姿能**精确**落在测试集同一物体系，不用配准；代价是「输入不是真照片」，见 §0 第 5 条。
- **轨道**：绕物体系原点的世界 z 轴扫 90° 或 30°（`--orbit worldz`），16 帧等分，polar 恒 60°。工具自带的 `rotate` 是绕相机自身 y 轴（轨道面倾斜，polar 60°→86°），保留为 `--orbit tool`，本轮没用。
- **两种驱动光流的深度**（其余全同）：
  - `g`：条件化真深度（背景推到 5×d）+ 真 K —— 隔离视频模型自身的一致性；
  - `z`：ZoeDepth + 工具自带 K（582.69）—— 只有一张照片的真实条件；平移按 `d_true/d_zoe` 缩回米制，归档位姿仍角度精确。
- **四个设置**：`g90 z90 g30 z30`，seed 0，每个 16 帧。
- **对照行**（同一受控 fit，2000 iters）：`frozen72 (live)` 同进程重跑的参考；`gt16@<tag>` **同 16 个目标位姿的 MuJoCo 渲染**（任何生成器的上限）；`gen16@<tag>` 生成帧（掩码 = 与角点背景色差 >30，去 <200 px 碎片）。
- **VGGT**：对生成帧和同位姿渲染各跑一次，与归档位姿比：逐帧旋转误差、单尺度最小二乘对齐后的相机中心误差、恢复的轨道角。
- **覆盖弧分析**（`scripts/x1_analyse.py`）：测试视角按方位角与轨道弧 [45°, 45°+span] 的距离分三组：弧内 / 45° 内 / 更远。

## 3. 位姿链验证（生成之前）

先把位姿链钉死，再让模型出图——否则分不清是模型不一致还是相机换算错了。

| 检查 | 结果 | 指针 |
|---|---|---|
| 物体系原点在 cam027 光轴上 | 投影偏主点 < 0.5 px（断言通过） | `scripts/x1_motionpro_orbit.py` `px0` 断言 |
| 每帧相机到轨道中心距离 = 0.3163 m、中心投影在主点 | 16/16 断言通过（容差 1e-9 / 0.5 px） | 同上 |
| 轨道形状 | r 0.3163 恒定、polar 59.99° 恒定、az 45→135°，每帧 6° | `camera_x1g90_G01.json`（box `RUN/`） |
| 位姿 → MuJoCo 相机 → 渲染 整条链 | 第 0 帧渲染 vs 输入裁剪图 **PSNR 89.03 dB、最大像素差 3**（EGL 抖动量级） | `scripts/x1_render_gt.py` 输出 |
| 物体在轨道上始终居中 | 16 帧渲染掩码占比 0.143→0.142 | 同上 |
| 光流量级 | 物体上平均 \|v\| 0→54.6 px（90°，第 15 帧） | 驱动脚本 `flow:` 行 |

## 4. 结果

### 4.1 生成本身

| | g90 | z90 | g30 | z30 |
|---|---|---|---|---|
| 生成 16 帧 | 53.6 s | ~55 s | 56.6 s | ~55 s |
| 峰值显存 | 13.15 GiB | 同 | 同 | 同 |
| 掩码占比 输入 0.143 → 第 15 帧 | 0.123 | — | 0.138 | — |
| PSNR 生成帧 vs 同位姿渲染（f0/f5/f10/f15） | 29.8/28.4/27.0/26.1 | 29.9/26.2/24.6/23.8 | 29.9/27.5/26.4/26.1 | 29.9/28.1/26.2/25.3 |
| PSNR 生成帧 vs **输入帧** | 29.8/26.9/26.5/26.1 | 29.9/25.5/24.5/23.7 | 29.9/27.0/25.8/25.2 | 29.9/27.1/25.4/24.6 |

权重加载 415 s（首个进程）；同进程第二组只需 23.8 s。指针：`data/poses_<tag>.json`、`data/check08_meta.json`。

生成帧离目标渲染和离输入帧一样远——模型没有朝目标视角移动内容。ZoeDepth 对这张黑底渲染的深度：中心 1.306 m 对真值 0.280 m（**4.6×**），但物体上比值 p10/p90 = 4.15/4.87（形状误差 ±8%）；所以 z 组与 g 组的差别来自这 ±8% 与 K 不匹配（582.69 vs 618.04），不是尺度。

### 4.2 受控 fit（G01，冻结 32 测试视角，2000 iters）

| 训练集 | 视角 | PSNR mean | PSNR min | SSIM | floater max | 弧内 | 45° 内 | 更远 |
|---|---|---|---|---|---|---|---|---|
| frozen72 (live) | 72 | **35.426** | 30.41 | 0.9558 | 0.028 | — | — | — |
| gt16@g90（渲染上限） | 16 | 32.179 | 22.79 | 0.9298 | 0.260 | 35.92 | 30.85 | 23.73 |
| **gen16@g90** | 16 | **28.348** | 20.68 | 0.8991 | 0.183 | 30.04 | 28.41 | 22.22 |
| gt16@z90 | 16 | 32.084 | 22.62 | 0.9293 | 0.256 | 35.87 | 30.72 | 23.60 |
| **gen16@z90** | 16 | **27.550** | 21.44 | 0.8877 | 0.249 | 28.56 | 27.99 | 22.47 |
| gt16@g30 | 16 | 31.166 | 22.32 | 0.9197 | 0.186 | 35.14 | 31.60 | 23.88 |
| **gen16@g30** | 16 | **27.545** | 20.89 | 0.8737 | 0.457 | 29.45 | 28.19 | 22.30 |
| gt16@z30 | 16 | 31.152 | 22.38 | 0.9197 | 0.190 | 35.13 | 31.58 | 23.87 |
| **gen16@z30** | 16 | **27.253** | 20.86 | 0.8779 | 0.402 | 29.28 | 27.73 | 22.52 |
| [记录] frozen72 @2k | 72 | 35.547 | 30.67 | 0.9566 | 0.028 | | | |
| [记录] dense300 @2k | 300 | 36.866 | 33.36 | 0.9649 | 0.014 | | | |
| [记录] dense300 @8k-match | 300 | 37.161 | 33.43 | 0.9692 | 0.013 | | | |

指针：`data/x1_fit_G01.json`（含逐测试视角 PSNR）；覆盖弧分组 `scripts/x1_analyse.py` 输出（弧内 n=14/7，45° 内 n=14/20，更远 n=4/5）。测试集 32 视角 polar 25–95°，方位角集中在 8–113°（弧外只有 5 个：143/187/232/277/322°）——它对 45–135° 弧偏友好，所以「弧内」那列是生成器最有利的读数，也只有 28.6–30.0。

读法：
- 生成帧相对同位姿完美渲染的**纯代价**：弧内 −5.9（g90）/ −7.3（z90）/ −5.7（g30）/ −5.9（z30）dB；整体 −3.8 到 −4.5 dB。
- floater 0.18–0.46 对基线 0.028：剪切过的罐身把高斯放到了真实轮廓之外（`check/08_video_orbit/gs_testviews_gen16_g90.png` 的重影与黑洞）。
- 30° 没有比 90° 好：内容不动，角度小只是形变小，但覆盖也小。
- z 组比 g 组差 0.3–0.8 dB：ZoeDepth 的 ±8% 形状误差再加 K 不匹配，不是主因；主因是模型本身。

### 4.3 VGGT 位姿恢复（16 帧，世界系 = 第 0 帧；单尺度对齐）

| 输入 | 旋转误差 mean / max | 相机中心误差 mean / max | 轨道角估计（f5/f10/f15）vs 目标 |
|---|---|---|---|
| g90 渲染 | 1.47° / 2.74° | 3.6 / 9.2 mm | 30.7/61.7/92.2 vs 30/60/90 |
| **g90 生成** | 5.32° / 11.28° | 10.7 / 29.1 mm | 33.6/66.8/**101.2** |
| **z90 生成** | 10.97° / 22.88° | 47.7 / 118.9 mm | 40.9/61.2/**71.3** |
| g30 渲染 | 0.86° / 1.64° | 1.0 / 1.9 mm | 10.3/21.0/31.0 vs 10/20/30 |
| **g30 生成** | 11.61° / 15.46° | 14.4 / 27.6 mm | 22.0/35.0/**42.7** |
| **z30 生成** | 10.66° / 20.83° | 8.8 / 23.5 mm | 17.4/33.6/**50.4** |

指针：`data/vggt_<tag>.json`（逐帧误差）。生成帧上的旋转误差随帧号单调增长（g90：0→11.3°；z30：0→20.8°），与形变累积一致。VGGT 峰值显存与用时见同一 JSON。对渲染的 1–1.5° 说明 VGGT 可以替代 COLMAP 处理我们自己的渲染（16 视角、90° 弧、纹理丰富的罐子——更难的对象没测）。

## 5. 没做的

- GEN3C（显存）；多 seed；`--orbit tool`；把上一段末帧当输入串接成更长轨道；用 VGGT 估的位姿（而非目标位姿）训 gsplat——生成内容本身不对，位姿换成估计值救不回来。
- 真照片输入（LIBERO 基准罐的渲染或实拍）：需要配准到测试集物体系，本轮刻意避开。
- 对象级多视角扩散（Zero123++/SV3D）——若继续探索轨，这是下一个，见 §0 第 5 条。

## 6. 坑

环境与工具链（都花了真时间）：

- **box 的非登录 shell 没有 `conda`**（在 `/root/miniconda3/bin`，不在 PATH）。`nohup bash script.sh` 里 `conda activate` 静默失败，后面的 `pip install torch` 会落到系统 Python。脚本里显式 `source /root/miniconda3/etc/profile.d/conda.sh`。
- **pip 的长连接被限到 ~0.55 MB/s**（清华、阿里云都一样），而新开的 curl 连接能到 2.2–3.7 MB/s。装 torch 全家桶（~3 GB）走 pip 要一小时以上。绕法：`conda create --clone appearance`（torch 2.5.1+cu121 已在），只 pip 小包——35 秒克隆 + 10 分钟小包（`scripts/x1_install3.sh`）。
- MotionPro 的 `requirements.txt` 钉 torch 2.4.1 / xformers 0.0.28，但 **torch 2.5.1+cu121 + xformers 0.0.28.post3 + torchvision 0.20.1 能跑**（本轮所有生成都在这套上）。三个上游遗漏：`sgm/modules/diffusionmodules/video_model_flow.py:9` 无条件 `import deepspeed`（requirements 里没有，所有用法都已注释）→ try/except（`scripts/motionpro_patch.diff`）；`pytorch-lightning==1.5.0` 要 `pkg_resources` → `setuptools<70`；`importlib` 是个假包。
- **GitHub 从 box 时通时断**（连接超时 135 s），MiDaS 仓库克隆重试才成功；`gh-proxy.com`、`ghproxy.net`、`ghfast.top` 都能代理 release 下载（HEAD 200），可作备胎。ZoeDepth 走 `torch.hub` 要两样：`~/.cache/torch/hub/intel-isl_MiDaS_master/`（git clone 即可）和 `checkpoints/ZoeD_M12_N.pt`（1.44 GB）。
- `huggingface-cli` 在新版 `huggingface_hub` 里已退役，只打印 `hf --help`；用 `hf download`。HF 预取（VGGT-1B 4.7 GB、CLIP ViT-H 3.9 GB）走 `HF_ENDPOINT=https://hf-mirror.com` 正常。
- 外层 Git Bash 会吃掉传给 `wsl.exe … ssh … '$var'` 的 `$`，`pgrep -f "…"` 的引号也会被拆——box 端逻辑一律写成脚本文件、`bash -s < file`。
- MotionPro 权重加载 **7 分钟**（6.35 GB fp32 checkpoint + CLIP ViT-H 从 ZFS 读），生成 54 s / 16 帧。多组轨道在一个进程里跑（`--degs 90,30 --tags …`）。
- 工具的 `rotate()` 绕的是**相机自身 y 轴**且中心是中心像素的**表面点**（ZoeDepth 量的），不是物体中心；照搬会得到倾斜且偏心 4 cm 的轨道。本轮用物体系原点 + 世界 z 轴，位姿链用「第 0 帧渲染 == 输入裁剪」钉死。

## 附：文件

- `scripts/x1_motionpro_orbit.py` 驱动（位姿归档 + 光流 + 生成 + 注册为 S3 split/condition）；`x1_render_gt.py` 同位姿 GT 渲染（注入相机到 `conditioning/G01/orig/model.xml`）；`x1_fit.py` 受控 fit；`x1_vggt.py`；`x1_pack_check.py`；`x1_analyse.py`；`x1_run_gen.sh`/`x1_run_more.sh` 编排；`x1_install3.sh` 环境；`motionpro_patch.diff`。
- `data/x1_fit_G01.json`、`x1_fit_smoke.json`（gt16@dry90z 冒烟）、`poses_*.json`、`vggt_*.json`、`check08_meta.json`。
- 验收：`check/08_video_orbit/`（仓库外）。
