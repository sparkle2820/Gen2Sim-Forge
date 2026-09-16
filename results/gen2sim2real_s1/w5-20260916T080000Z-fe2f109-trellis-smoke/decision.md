# W5 步骤 0：TRELLIS.2 三档分辨率的显存与墙钟；生成网格**不水密**且分辨率越高越糟

日期：2026-09-16。代码基线：main `fe2f109`。
环境：`trellis2`（box），单卡 RTX 3090（24 GiB）。模型 `microsoft/TRELLIS.2-4B`。
脚本：本目录下 `w5_trellis_smoke.py`、`w5_sweep.sh`、`w5_meshcheck.py`。

## 结论（TL;DR）

**显存不是问题，三档全部装得下一张 3090，不需要降分辨率，也不需要切 EmbodiedGen。**

| `pipeline_type` | 峰值（nvidia-smi） | torch 分配 | torch 保留 | 总墙钟 | 管线网格顶点/面 |
|---|---:|---:|---:|---:|---|
| `512` | **4824 MiB** | 3052 | 3464 | 142.3 s | 1 517 262 / 3 268 662 |
| `1024` | **14466 MiB** | 9393 | 10082 | 212.5 s | 6 934 920 / 14 226 060 |
| `1024_cascade`（默认） | **13392 MiB** | 8636 | 9502 | 216.4 s | 6 209 123 / 12 836 044 |

1024 的峰值离 24 GiB 还有约 9 GiB 余量。
⚠️ 盘上 16 GiB 的 checkpoint **不是一次性全驻留**：`pipeline.cuda()` 之后
nvidia-smi 只涨了 261 MiB，权重是按需上卡的。所以「按 checkpoint 体积估显存」
在这里会高估三倍以上。

**分阶段（1024）**：`from_pretrained` 82.2 s（从盘加载）、`run` 73.8 s、
`to_glb` 41.0 s、`export` 12.5 s。512 的 `run` 只要 20.6 s。
加载占了总时间的四成，**同一进程内跑多个 seed 可以摊掉它**（W5 步骤 1 要跑 3 个 seed）。

## 1. 一条影响后续设计的结果：生成网格不水密

```
sample_512.glb            696496 verts   964362 faces  watertight=False  winding=True  euler=16196
sample_1024_cascade.glb   800792 verts   970194 faces  watertight=False  winding=True  euler=37327
sample_1024.glb           868051 verts   983096 faces  watertight=False  winding=True  euler=51946
```

闭合亏格 0 曲面的 Euler 数应为 2。实测 16 196 / 37 327 / 51 946，
意味着上万处边界或把手。**绕向是一致的**，所以缺的是补洞而不是翻面。

**分辨率越高，缺陷越多**（16 196 → 51 946）。计划 §4 把 `manifold3d` 水密修复
列为 v2 起的硬门（因为 W5b 要打印），这条结果说明它**不是走过场，是主战场**；
并且「1024 更保真所以更该用 1024」在**可打印性**这个维度上不成立，
选哪一档要等修复代价测出来再定。**修复代价本轮未测。**

## 2. 到达物理化的网格是被抽稀过的

管线输出 326.9 万–1422.6 万面，而 GLB 里只有 96.4 万–98.3 万面。
差额来自 `example.py` 的 `to_glb(decimation_target=1000000)`。
所以 S2 六步物理化拿到的是**抽稀后**的网格，不是 `pipeline.run()` 的原始输出；
两者的水密性可能不同，**本轮只测了 GLB 那一份**。

尺度：GLB 的包围盒是 1.004 × 0.923 × 0.387（无量纲，归一到 `[-0.5, 0.5]`）。
与计划一致：TRELLIS.2 输出**无度量尺度**，要按 LIBERO `tomato_sauce` 的 bbox 缩放。

## 3. 路上修掉的两件事

**（a）缺一个 checkpoint，且报错指向错误的位置。**
`pipeline.json` 的 `sparse_structure_decoder` 指向**另一个仓库**
`microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16`，而当初的
`trellis2_download.sh` 只下了 `microsoft/TRELLIS.2-4B`。加载器把它当成
TRELLIS.2-4B 的内部路径去请求，于是报的是
`HEAD .../TRELLIS.2-4B/resolve/main/microsoft/TRELLIS-image-large/ckpts/...`
这样一个不存在的嵌套 URL，看起来像网络问题。
box 的 huggingface.co 不通但**有外网**（raw.githubusercontent 返回 301），
当初就是走 `HF_ENDPOINT=https://hf-mirror.com` 下的；补下这一个文件即可（147 MB）。

**（b）`example.py` 的 GLB 导出在这个环境里必崩。**
`glb.export(path, extension_webp=True)` → `PIL._webp` 没有 `HAVE_WEBPANIM`
（Pillow 与 libwebp 版本错配）。探针改为先试 webp、失败落回 PNG 并**记录**用了哪种，
不静默替换。本轮三份 GLB 都是 PNG 贴图，72–83 MB。
⚠️ Pillow **未修**，只是绕开了；要 webp 贴图得先修环境。

## 4. 探针自身的一处缺陷，已修

第一次跑到最后一步才崩（就是上面的 webp），**把前面所有显存与耗时测量一起丢了**。
现在测量边取边写进模块级 `PARTIAL`，`__main__` 兜底落盘，晚期阶段失败也留得下
早期数字。

## 5. 这个结果还不能读成什么

- **一张输入图（仓库自带的 `assets/example_image/T.png`）、一个 seed（42）。**
  番茄酱盒的照片**还没有**；那是步骤 1 的输入，需要先拿到一张。
- 只测了单进程独占一张卡。与仿真同时驻留**未测**——不过 512 峰值 4.8 GiB
  意味着它与 W4c 测的 N=32 仿真（4312 MiB）同卡共存是有可能的，**未验证**。
- `1536_cascade` **未测**。
- 水密修复的代价（`manifold3d` 的时间、修复后几何偏差）**未测**，这是步骤 2 的事。
- 原始（未抽稀）网格的水密性**未测**。
- 付费 API：0。

## 6. 下一步

W5 步骤 1：同一输入 3 个 seed。需要先有一张番茄酱盒的照片。
建议在**同一进程内**跑 3 个 seed 以摊掉 82 s 的加载。
分辨率先用 `512`（峰值 4.8 GiB、run 20.6 s、缺陷最少），
等步骤 2 测出修复代价后再决定是否上 `1024`。
