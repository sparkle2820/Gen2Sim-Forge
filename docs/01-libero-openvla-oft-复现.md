# LIBERO + OpenVLA-OFT 复现报告

**日期**: 2026-07-02
**硬件**: 云 GPU LXC 容器 — 双 NVIDIA RTX 3090 24GB × 2 (单卡训练使用 1 张)
**论文**: [OpenVLA-OFT: Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success](https://github.com/moojink/openvla-oft)

---

## 1. 项目背景

OpenVLA-OFT 是对 OpenVLA-7b 的高效微调框架，使用 LoRA 对 Vision-Language-Action 模型进行下游任务适配。本报告记录在 LIBERO 基准套件上的复现过程。

---

## 2. 环境搭建

### 2.1 硬件环境

| 组件 | 配置 |
|---|---|
| GPU | 2× NVIDIA RTX 3090 24GB |
| CPU | Intel Xeon (LXC 共享) |
| 内存 | 128 GB |
| 硬盘 | 1 TB |
| 系统 | Ubuntu 24.04 (LXC 容器) |

### 2.2 软件环境

| 组件 | 版本 |
|---|---|
| Python | 3.10 |
| PyTorch | 2.2.0+cu121 |
| CUDA | 12.1 |
| transformers | 4.40.1 (moojink fork) |
| peft | 0.11.1 |
| flash-attn | 2.5.5 |
| TensorFlow | 2.15.0 |
| TFDS | 4.9.3 |
| dlimp | 0.0.1 (moojink) |
| protobuf | 4.25.9 |

### 2.3 Conda 环境

```bash
conda activate openvla-oft
# 环境路径: $CONDA_ENV/
```

---

## 3. 数据集准备

### 3.1 LIBERO 数据集

LIBERO 提供 5 个专家演示套件：

| Suite | 任务数 | 演示数 | HDF5 大小 | RLDS 大小 |
|---|---|---|---|---|
| libero_spatial | 10 | 500 | 5.9 GB | 3.1 GB |
| libero_object | 10 | 500 | 7.0 GB | 4.2 GB |
| libero_goal | 10 | 500 | 6.0 GB | 2.9 GB |
| libero_10 | 10 | 500 | 13 GB | 6.2 GB |
| libero_90 | 90 | 4500 | 63 GB | 8.5 GB |

### 3.2 HDF5→RLDS 转换

OpenVLA-OFT 使用 RLDS (TFRecord) 格式加载数据。HDF5 格式的专家数据集需要转换为：

```
{data_root_dir}/
  libero_spatial_no_noops/
    1.0.0/
      features.json
      dataset_info.json
      *.tfrecord
```

**转换脚本**: `scripts/convert_hdf5_to_rlds.py`

关键技术细节：
- 图像旋转 180°（上游 LIBERO 环境返回的图片被旋转了）
- 动作格式：7 维 EEF delta pos(3) + delta axis-angle(3) + gripper(1)
- 状态格式：8 维 eef_pos(3) + eef_ori(3) + gripper_state(2)

### 3.3 数据加载 Fallback

由于 TFDS 不识别自生成数据集的分片映射（Shard empty 错误），在 `prismatic/vla/datasets/rlds/dataset.py` 中添加了 `dlimp.DLataset.from_tfrecords()` fallback 路径，当 `from_rlds()` 失败时自动降级。

---

## 4. 模型权重

| 组件 | 路径 |
|---|---|
| OpenVLA-7b 权重 | `$PROJECT_ROOT/weights/openvla-7b/` (14.6 GB, 3 shard) |
| LoRA adapter (rank=32) | 训练中注入 |

---

## 5. 训练配置

### 5.1 超参数

| 参数 | 值 |
|---|---|
| Batch size (per GPU) | 1 |
| Gradient accumulation | 8 |
| Effective batch size | 8 |
| Learning rate | 5e-4 |
| LR schedule | MultiStepLR (decay at 100k steps) |
| Max steps | 200,000 (论文推荐) |
| LoRA rank | 32 |
| LoRA dropout | 0.0 |
| Action head | L1 Regression |
| Image augmentation | True（论文默认）/ False（测试） |
| Precision | FP32 (未使用 BF16) |

### 5.2 训练命令

```bash
cd $PROJECT_ROOT
source $PROJECT_ROOT/miniconda3/bin/activate openvla-oft
export WANDB_MODE=disabled
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  vla-scripts/finetune.py \
  --vla_path $PROJECT_ROOT/weights/openvla-7b \
  --data_root_dir $PROJECT_ROOT/datasets/rlds \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir $PROJECT_ROOT/runs \
  --batch_size 1 \
  --grad_accumulation_steps 8 \
  --max_steps 200000 \
  --save_freq 10000 \
  --learning_rate 5e-4 \
  --use_l1_regression True
```

### 5.3 GPU 显存占用

OpenVLA-7b + LoRA (r=32) + batch_size=1 约占用 **~23 GB** 显存（3090 24GB 刚好容纳）。如果使用双卡 DDP（`--nproc_per_node=2`），LXC 容器的 NCCL IPC 通信需要额外配置 `NCCL_P2P_DISABLE=1`。

---

## 6. 训练结果

### 6.1 测试运行

用 libero_spatial 跑了 10 step 的验证性训练：

- ✅ 数据加载正常（62,250 transitions）
- ✅ 模型前向传播正常
- ✅ L1 loss 计算正常
- ✅ 梯度回传正常
- ✅ Checkpoint 保存正常

### 6.2 Checkpoint 输出

```
runs/openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--10_chkpt/
├── action_head--10_checkpoint.pt   (302 MB)
├── lora_adapter/                   (LoRA 权重)
├── dataset_statistics.json         (数据统计: mean/std)
├── tokenizer.json
├── tokenizer.model
├── processor_config.json
└── preprocessor_config.json
```

### 6.3 产出的文件类型

训练完成后产出：
- **LoRA adapter** (`lora_adapter/`): 轻量微调权重，~几百 MB
- **Action head checkpoint** (`action_head--*.pt`): 动作预测头权重
- **Dataset statistics** (`dataset_statistics.json`): 用于推理时的动作反归一化

---

## 7. 查看结果命令

### 7.1 连接训练机

本项目的重活跑在一台远程 GPU 主机上（双 RTX 3090）。具体主机地址、端口、账号与密钥
**不写入本仓库**；请用自己的 `~/.ssh/config` 定义一个别名，例如：

```
Host gpu-train
    HostName  <your-host>
    Port      <your-port>
    User      <your-user>
    IdentityFile ~/.ssh/<your-key>
```

之后所有命令统一用 `ssh gpu-train` / `scp gpu-train:<path> <dest>`。

### 7.2 查看训练 checkpoint

```bash
# 进入 openvla-oft 环境
source $PROJECT_ROOT/miniconda3/bin/activate openvla-oft
cd $PROJECT_ROOT

# 列出所有 run
ls runs/

# 查看最新 checkpoint
ls -la runs/openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--10_chkpt/
```

### 7.3 查看数据集统计

```bash
python3 -c "
import json
d = json.load(open('runs/openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--10_chkpt/dataset_statistics.json'))
print(json.dumps(d, indent=2))
"
```

### 7.4 用训练好的模型做推理

```bash
# 推理命令（需要进一步调试）
python experiments/robot/libero/run_libero_eval.py \
  --vla_path $PROJECT_ROOT/weights/openvla-7b \
  --checkpoint_dir runs/openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--10_chkpt \
  --suite libero_spatial \
  --task_id 0
```

### 7.5 从本机 SCP 下载 checkpoint

```bash
scp -O -r 'gpu-train:$PROJECT_ROOT/runs/openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--10_chkpt' \
  ~/Downloads/
```

---

## 8. 发现的坑 & 解决方案

| 问题 | 原因 | 解决 |
|---|---|---|
| `ModuleNotFoundError: No module named 'libero'` | pip install -e 后 `top_level.txt` 为空 | 手动创建 `.pth` 文件指向 LIBERO 目录 |
| `KeyError: 'action'` | dlimp from_tfrecords 返回 keys 带 `steps/` 前缀 | 添加 `_strip_steps_prefix` 函数解包嵌套 key |
| `Shard empty` | TFDS ReadOnlyBuilder 不识别自生成数据的 file mapping | dlimp from_tfrecords fallback |
| NCCL 初始化崩溃 | LXC 容器不支持 GPU P2P 通信 | `NCCL_P2P_DISABLE=1`，单卡训练 |
| CUDA OOM (batch=4) | OpenVLA-7b + LoRA 占用 ~22GB | batch_size=1, gradient_accumulation=8 |
| `UnboundLocalError: _strip_steps_prefix` | 内嵌函数定义在 try/except 分支内 | 移到模块级别 |

---

## 9. 评估环境打通（补记）

`§5` 的训练环境当初只配到「够训练」（RLDS/tfrecord 路径不 import robosuite），第一次跑
评估暴露一连串缺包与版本冲突。按顺序修复：

1. `ModuleNotFoundError: robosuite` → `pip install -r experiments/robot/libero/libero_requirements.txt`
   ⚠️ 该文件里 robosuite→numpy、opencv 是**无上限依赖**，pip 会拉最新大版本连环炸栈。
2. numpy 被升到 2.x，`tensorflow 2.15 需 numpy<2` → `pip install 'numpy==1.26.4'`
3. `opencv-python 5.x` 绑死 numpy≥2 且 `import cv2` 缺 `libGL.so.1`
   → `pip install 'opencv-python==4.10.0.84'`
   → `apt-get install -y libgl1 libglib2.0-0 libegl1 libgles2 libosmesa6 libglfw3`
4. **容器无 NVIDIA EGL**（`/usr/share/glvnd/egl_vendor.d/` 只有 `50_mesa.json`）→ `MUJOCO_GL=egl`
   报 `Cannot initialize a EGL device display` → 改用 **`MUJOCO_GL=osmesa`**（CPU 软渲染），
   约 17–27 s/episode。
   ⚠️ 裸 `mujoco.Renderer` 测试会**假通过**（悄悄退回 Mesa 软渲染）；必须测 robosuite 真实路径。
5. `robosuite 1.4.1` 与 `mujoco 3.10` 不兼容（`mj_fullM` 签名变成 `(m,d,dst)`）
   → `pip install 'mujoco==3.9.0' 'numpy==1.26.4'`（numpy 必须同命令钉住，否则 pip 又升回 2.x）。

### 9.1 已验证可用的版本组合

```
mujoco 3.9.0 | numpy 1.26.4 | opencv-python 4.10.0.84 | robosuite 1.4.1
MUJOCO_GL=osmesa   # 无头容器只能 CPU 软渲染
```

⚠️ 所有 `pip install` 前先确认提示符是目标环境。曾在 `base`（Python 3.13）里装过一次，
装成 cp313 wheel，白装。

### 9.2 实际复现结果

| 项 | 值 |
|---|---|
| checkpoint | libero_spatial 训练 **30,000 步**（目标 200,000 步） |
| 成功率 | **≈ 98%**（Task0 49/50），官方 OFT 报 ~97.1% |
| 评估规模 | 50 trials/task × 10 tasks = 500 episodes |
| 评估耗时 | osmesa 下全 suite 约 2.5–3 h |

即 **只训到 3 万 / 20 万步就已达论文级**，本 suite 跑满 20 万步是过度训练。

### 9.3 ⚠️ 重要更正：这份 98% 用的不是官方数据

本次复现使用的 RLDS 是**前人用转换脚本从原始 LIBERO 500 条演示本地生成**的变体
（`libero_spatial` = **500 trajectories / 62,250 transitions**），未做失败过滤。

官方 `openvla/modified_libero_rlds` 的 `libero_spatial_no_noops` 实际是
**432 episodes / 52,970 transitions**（已由 HF `dataset_info.json`、官方 OFT checkpoint 的
`dataset_statistics.json`、以及 `physical-intelligence/libero` parquet 三方交叉验证，
q01/q99 全同到 `7.6e-08`）。

**结论**：上表 98% 是在 500-集本地变体上训出来的，与官方 97.1% 不构成严格同数据对照。
后续任何「严格复现 OFT」的声明都必须用 432 集官方数据重训。

---

## 10. 下一步工作

1. **完整训练**: 用 `--max_steps 200000` 完整训练 libero_spatial
2. **多 suite 训练**: 扩展到 libero_object、libero_goal、libero_10
3. **推理评估**: 使用 `run_libero_eval.py` 做 success rate 测试
4. **跑分**: 与论文中的 LIBERO 基准对比（注意 §9.3 的数据口径）
5. **双卡 DDP**: 解决 NCCL 问题后用两张 3090 并行训练
6. **纯 Torch 数据路线**: 见 `pipeline/prismatic_patches/torch_libero.py`，可彻底移除
   TensorFlow/dlimp/tfds 依赖（tf 在本仓库唯一用途就是 RLDS 加载）

---

## 参考文献

1. Moo Jin Kim et al. "OpenVLA-OFT: Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success." 2024.
2. Bo Liu et al. "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning." NeurIPS 2023.
3. OpenVLA Team. "OpenVLA: An Open-Source Vision-Language-Action Model." 2024.

