# Gen2Sim2Real Survey S0 证据索引

上一层：[`pipeline/appearance/README.md`](../../pipeline/appearance/README.md) ·
验收基准：[`Gen2Sim2Real-GS-Survey/流程手册.md`](../../../Gen2Sim2Real-GS-Survey/流程手册.md)

## 裁决与范围

**Survey S0 已通过，主线现在位于 S1 入口。** 这只裁决 MuJoCo/OpenGL c2w、
gsplat/OpenCV viewmat 与像素光栅方向；解析式三色校准靶不是训练得到的真实资产，
因此 repo P1、Survey S3、画质 QA 和策略收益仍为 `INCOMPLETE`。

正式 PASS run 为
[`s0-camera-align-20260905T041534Z-a3ba5a27`](s0-camera-align-20260905T041534Z-a3ba5a27/run_manifest.json)：

- motion gate 实际裁决了 7 个唯一 observed c2w、首帧水平、`0.698446 m`
  平移跨度与 `69.0985°` 旋转跨度；commanded/observed 最大差 `2.22e-16`。
- 正例 centroid error p50/p95/max 为
  `0.088929/0.137395/0.164365 px`；marker/silhouette IoU 下界为
  `0.962335/0.972841`。
- `viewmat @ c2w` 对约定变换的最大误差为 `4.44e-16`。
- 水平镜像、垂直翻转、右移 1 px 三种负控全部失败。
- MuJoCo `3.9.0`、锁定的 gsplat `1.5.3`、torch `2.5.1+cu121`，单张 RTX 3090；
  CUDA 扩展 SHA-256 为 `485ca0377ed41e86304d12eca42b2c3ef5701ef769166ab3e0d3ae68a1fdd864`。
- 清单逐一哈希了 gsplat 包内全部 24 个 Python 文件及 distribution `RECORD`；
  每帧保存 float32 GS RGB、MuJoCo RGB/segmentation 和精确 masks。
- manifest 覆盖的 53 个文件在远端与本地分别重算，均为 0 个缺失或哈希差异。

入口：

- [运行清单](s0-camera-align-20260905T041534Z-a3ba5a27/run_manifest.json)
- [运行清单外部 SHA-256 根](s0-camera-align-20260905T041534Z-a3ba5a27.manifest.sha256)
- [逐帧指标、motion gate 与负控](s0-camera-align-20260905T041534Z-a3ba5a27/artifacts/alignment_report.json)
- [逐帧 c2w/viewmat/K](s0-camera-align-20260905T041534Z-a3ba5a27/artifacts/camera_frames.json)
- [native / gsplat / overlay 联系表](s0-camera-align-20260905T041534Z-a3ba5a27/artifacts/contact_sheet_native_gsplat_overlay.png)
- [随运行冻结的源码](s0-camera-align-20260905T041534Z-a3ba5a27/source/pipeline/appearance/s0_gsplat_alignment.py)

## 失败前证据

[`s0-camera-align-20260905T034119Z-4471632a`](s0-camera-align-20260905T034119Z-4471632a/run_manifest.json)
是真实 CUDA `ERROR` run：原校准靶在一个斜视角发生自遮挡，正例门失败、负控门
仍通过。它与第一份成功证据
[`s0-camera-align-20260905T034550Z-5f7730a2`](s0-camera-align-20260905T034550Z-5f7730a2/run_manifest.json)
的 `thresholds.json` 字节 SHA-256 均为
`36b4a7e56d70bb6510a9dd30543e05d6af2c54bc24a15e661babd9fa2bedc059`；
修复扩大了标记投影间距并加入水平起始位姿，没有放宽像素门限。正式 run 又新增
commanded/observed、唯一位姿及平移/旋转跨度门；原五项像素阈值保持不变，门只收紧。

## 环境边界

本次运行锁定并校验 `gsplat==1.5.3`，但 `pipeline/requirements-main.txt` 仍不能
原样重建该 GPU 环境：它未列 `gsplat`，且 torch pin 与实跑版本不同。S0 的 demo
退出条件已满足；后续若要求一键重建，应新增独立 appearance GPU profile，不能把
该缺口误写成 P1/S3 已完成。
