# 上游依赖、许可与边界

## 1. 上游项目

| 项目 | 许可 | 已核验版本 | 我们的使用方式 |
|---|---|---|---|
| [CoACD](https://github.com/SarahWeiii/CoACD) | MIT | release `1.0.11`，commit `b678aa0802996fa03e1ec0e68bd05acf8cd20cf9`（submodule `3rd/cdt` = `ec03b30`，`CDT/tests/Catch2` = `914aeec`，shallow） | 只作为 Python 包 `coacd==1.0.11` 调用，**未修改源码**。官方 wheel SHA256 `a60f700a52e5b40462e508c14bb756cd63ce7e6a95ff72ae0b1592be1dbb0106`，与 PyPI 公布 digest 一致 |
| [openvla-oft](https://github.com/moojink/openvla-oft) | MIT | fork 自 upstream main | 我们的改动以 `pipeline/upstream_patches/*.patch` 形式交付，**不复制上游源码** |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | 见上游 | `0.1.0` (editable) | 只读使用其任务、资产、initial states 和 `_check_success`；**未覆盖任何原始 MJCF / mesh** |
| [mujoco_warp](https://github.com/google-deepmind/mujoco_warp) | Apache-2.0 | 官方 PyPI `3.10.0.2`（Google DeepMind × NVIDIA，Newton 项目的一部分） | 只作为依赖调用，**未打本地物理补丁** |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache-2.0 | `3.9.0`（评估侧另用 `3.2.3`） | 只作为依赖调用 |
| [robosuite](https://github.com/ARISE-Initiative/robosuite) | MIT | `1.4.1` | 只作为依赖调用 |
| [manifold3d](https://github.com/elalish/manifold) | Apache-2.0 | `3.4.1` | 仅用于 `simple_rack` 的 watertight boolean union 预处理 |

**本仓库没有修改上述任何项目的源码。** 全部改动位于我们自研的适配层、脚本、测试和文档。

---

## 2. 资产分发边界

### 2.1 本仓库**不包含**的内容

| 内容 | 体积 | 原因 |
|---|---:|---|
| LIBERO 源 visual mesh（41 个 `.obj`） | 74.8 MB | LIBERO 派生资产，分发许可存疑；可从 LIBERO 安装目录重新取得 |
| 大体积纹理（8 份 7–13 MB `.png`） | 79.7 MB | 同上，且是逐候选的重复副本 |
| MuJoCo 编译产物（`.msh`） | 20.3 MB | 可由 MJCF 重新编译得到 |

### 2.2 本仓库**包含**的内容

- **CoACD 输出的凸包 collision mesh** —— 这是我们运行 CoACD 产生的**衍生几何**，
  附带完整 manifest（输入 SHA256、全部参数、工具版本、耗时、闭合性、凸性）。
- 全部**结构化实测数据**（JSON / CSV / log）与**证据图**（overlay 三视图、frontier 图）。
- 79 个**自研脚本**与 20+ 个门禁回归测试。

⚠️ 上述 CoACD 输出**几何上派生自 LIBERO 的 visual mesh**。本仓库为**私有**仓库，
仅供内部研究使用。**公开化之前必须重新核对 LIBERO 的资产分发许可**，
不能因为体积小就自动公开。

---

## 3. 数据集许可提醒

| 数据集 | 许可 | 约束 |
|---|---|---|
| `openvla/modified_libero_rlds` | 见上游 | 学术使用 |
| `physical-intelligence/libero` | 见上游 | 学术使用 |
| **`robbyant/libero-long-lerobot`** | **CC BY-NC-SA** | **非商用**。学术随便用，**严禁混入任何商业交付物** |
| LingBot-VA 代码与权重 | Apache-2.0 | 无商用限制（但配套数据集有，见上行） |

---

## 4. 凭据与隐私

本仓库在打包时已剔除全部凭据：训练机主机地址、端口、账号、SSH 私钥路径、
VNC 密码，以及进程 PID。这些信息**从未出现在结构化数据（JSON/CSV/log）中**，
只存在于原始迭代日志里，而那份日志**不进入本仓库**。

`results/**` 下机器生成的 provenance JSON 中保留了当时的绝对文件路径
（形如 `/root/mujoco_warp_artifacts/...`、`/home/<user>/openvla-oft/...`）。
这是**有意保留**的：改写它们会破坏 `SHA256SUMS` 与 `source_manifest.json` 的可核验
链条，与本项目「证据不删不改」的原则冲突。这些路径不含主机名、账号或密钥。

人类可读的文档与可执行脚本中的路径**已全部改为环境变量或仓库相对路径**
（`$PROJECT_ROOT` / `$ARTIFACT_ROOT` / `$ASSET_PYTHON` / `$RUNTIME_PYTHON` 等）。

---

## 5. 致谢

- 学长在 2026-07-15 提出的三条关键建议塑造了本项目的方向：
  ① 用 CoACD 做碰撞资产简化；② 必须有 MJCF 可视化工具检查 collision vs visual；
  ③ **走轻量化后训练路线，不做大规模预训练**。第三条是本项目全部技术选型的前提。
- CoACD、MuJoCo、MuJoCo-Warp、LIBERO、OpenVLA-OFT、robosuite 的作者与维护者。
