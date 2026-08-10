# MJWarp → RLDS 转换器

把 MJWarp 重渲染的 LIBERO 语料（parquet，`physical-intelligence/libero` schema）
转成 **RLDS**，因为 TurboVLA 与 OpenVLA-OFT 的训练路径都只吃 RLDS。

## 来源

派生自官方已验证工具 **[`moojink/rlds_dataset_builder`](https://github.com/moojink/rlds_dataset_builder)**
（MIT，commit `6174b0b`），文件 `LIBERO_Spatial/LIBERO_Spatial_dataset_builder.py`。
**`conversion_utils.py`（225 行，多线程写入机制）原样使用，未改一字**；
`FeaturesDict` 与 RLDS 发射逻辑保留官方结构。**只有 `_parse_example` 的数据源变了。**

## 三处刻意偏离官方

每一处若照抄都会**静默**毁掉数据集：

1. **不做 180° 旋转。** 官方对 HDF5 做 `[::-1,::-1]`（他们平台上 LIBERO 帧是倒的）；
   我们的 parquet 写入时已是 policy-facing。再转一次 → 策略照跑、动作看着合理、
   每个 episode 失败。`test_smoke_builder.py` 直接对着 parquet 字节断言原样透传。
2. **不发 `joint_state`。** 我们没有这个量，TurboVLA 的 loader 也不读它。
   **填零是静默撒谎**，所以从 FeaturesDict 里删掉——要用的人会硬报错。
3. **指令来自 `meta/tasks.jsonl`**（经 `task_index`），不是从文件名解析。
   index 查不到 → `KeyError`，绝不发空字符串。

另加一条官方没有的检查：**episode 内 `frame_index` 必须严格递增**。
两份语料 `episode_index` 重叠被拼成一个 episode 时会当场报错，而不是变成
莫名其妙的训练损失。

## 用法

```bash
cd <repo>/MJWarp_LIBERO
MJWARP_RLDS_SOURCE=<parquet 语料根> PYTHONPATH=<repo> \
CUDA_VISIBLE_DEVICES= TF_CPP_MIN_LOG_LEVEL=2 \
  tfds build --overwrite --data_dir <输出目录>
```

⚠️ **这一步不需要 GPU** —— 纯格式搬运（解 PNG、编 JPEG、写 TFRecord），
渲染早在上游 `build_mjwarp_demo_dataset.py` 完成。官方 README 也要求关 GPU。

⚠️ 若目标机器到不了 `googleapis.com`，tfds 会每次花 61 秒探测 `gs://tfds-data`
上不可能存在的预构建 info。builder 里已设 `gcs_utils._is_gcs_disabled = True`
（**这是模块级标志，没有对应环境变量**）。

## 验收

```bash
python test_smoke_builder.py   # 3 个 episode，含朝向断言（不重复 180° 旋转）
python verify_rlds.py          # 走 TurboVLA 的真实读法验证字段与形状
python count_rlds.py           # 全量步数必须等于 parquet 行数
```

## 环境

`openvla-oft` conda 环境本就有官方钉版 tf **2.15.0** + tfds **4.9.3**；
另需 `pyarrow==15.0.2`（15.x 是最后一条对 numpy 1.x 编译的线，
装后 numpy 保持 **1.26.4** 不变）。
