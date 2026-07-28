# CoACD 资产管线进度、参数与验证结果

更新时间：2026-07-17

本文只汇总与 CoACD 碰撞资产生成、接入和验收直接相关的内容。

## 1. 当前结论

| 项目 | 当前结论 |
|---|---|
| 工具链 | 资产生成、独立候选、MJCF 审计、viewer、完整任务 override、Graph/语义/吞吐门均已接通 |
| 已验证对象 | LIBERO Spatial task 0 的 `akita_black_bowl`，任务中有两个实例 |
| 当前最优候选 | 15 hull；`real_metric=False`；normalized threshold `0.071570370225`；MCTS `depth=5,nodes=40,iterations=250`；PCA on；`Z=+0.0015942 m` |
| 任务语义 | 五条官方 demo × 八个 MJWarp worlds，CPU LIBERO 最终裁决 `40/40` |
| MJWarp 吞吐 | 三轮交错复测中位数 `242,165/s`，原始为 `206,785/s`，即稳定 `1.171x` |
| 当前决策 | 15-hull 候选晋级为黑碗首选 CoACD artifact；在真实 Flow+MJWarp 长时门前不改全项目默认 |
| 工程价值 | 已证明可追溯资产可在不改引擎源码的情况下进入 MuJoCo 编译、MJWarp rollout 和 Flow 更新同一管线 |

CoACD 当前是 MuJoCo 与 MJWarp 共用的碰撞资产预处理层：

```text
原始 visual mesh
  -> CoACD convex decomposition
  -> 独立候选 MJCF / 完整任务内存 override
  -> MuJoCo 编译、属性审计和 CPU 官方成功裁决
  -> MJWarp GPU Graph、专家回放和吞吐测试
```

没有修改 MuJoCo、MJWarp、LIBERO 或 robosuite 引擎源码，也没有覆盖 LIBERO 原始
mesh/MJCF。

## 2. 上游版本与环境

| 项目 | 已验证值 |
|---|---|
| CoACD 仓库 | `https://github.com/SarahWeiii/CoACD` |
| 许可证 | MIT |
| release | `1.0.11` |
| commit | `b678aa0802996fa03e1ec0e68bd05acf8cd20cf9` |
| Python package | `coacd==1.0.11` |
| trimesh | `4.12.2` |
| numpy | `1.26.4` |
| MuJoCo | `3.9.0` |
| mujoco-warp | `3.10.0.2` |
| warp-lang | `1.14.0` |

官方离线 wheel：

```text
coacd-1.0.11-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
size   = 2,640,170 bytes
sha256 = a60f700a52e5b40462e508c14bb756cd63ce7e6a95ff72ae0b1592be1dbb0106
```

该 SHA 与 PyPI 公布的 digest 一致。wheel 已通过 `--no-index --no-deps` 安装到 LXC 的
`$CONDA_ENV`，远端 import 和三项资产测试均通过。

## 3. 输入资产与首轮参数（28-hull 基线）

### 3.1 输入资产

| 字段 | 值 |
|---|---|
| 对象 | `akita_black_bowl` |
| visual OBJ | `LIBERO/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.obj` |
| source SHA256 | `026d7a302a831a595cf011580ff8fbe6f4c0234c478af96d6f42344822bc18a5` |
| MJCF scale | `[0.7, 0.7, 0.7]`，分解前已应用 |
| 原网格 | 37,426 vertices；42,522 faces；非 watertight |
| 缩放后 extents | `[0.1117781, 0.1112601, 0.0526498] m` |

### 3.2 首轮 CoACD 参数

| 参数 | 值 |
|---|---:|
| `real_metric` | `true` |
| `threshold` | `0.005 m` |
| `max_convex_hull` | `32` |
| `max_ch_vertex` | `64` |
| `decimate` | `true` |
| `resolution` | `2000` |
| `preprocess_mode` | `auto` |
| `preprocess_resolution` | `50` |
| `mcts_max_depth` | `3` |
| `mcts_nodes` | `20` |
| `mcts_iterations` | `150` |
| `merge` | `true` |
| `pca` | `false` |
| `apx_mode` | `ch` |
| `extrude` | `false` |
| `extrude_margin` | `0.01` |
| `seed` | `0` |

`real_metric=true` 时 threshold 的单位直接是米。原扫描网格不闭合，CoACD 的 auto
preprocess 正常处理后再分解。

### 3.3 首轮分解输出

| 指标 | 结果 |
|---|---:|
| asset key | `akita_black_bowl-026d7a302a` |
| 耗时 | `54.7248 s` |
| convex parts | `28` |
| 合计 vertices | `1,781` |
| 合计 faces | `3,450` |
| watertight | `28/28` |
| convex | `28/28` |
| MuJoCo 编译 | `28/28` 成功 |
| schema | `1` |
| 正式 `index.json` SHA256 | `ba043936d1a053c158b99035a6b1616361dff480d15b0fa1679b071ca395672f` |

## 4. 首轮候选构造与物理属性

单个黑碗原 MJCF 使用 40 个 collision box。候选生成器将其替换为 28 个 convex mesh，
同时复制到新的候选目录，不改源文件。

| 字段 | 结果 |
|---|---|
| source MJCF SHA256 | `18c1074cfa09baea739bb75928f9bd2bd80e22ac18655f6a27f005dbf77ccfda` |
| body | `object` |
| collision group | `0` |
| 单对象替换 | 40 boxes -> 28 convex meshes |
| 完整 task 替换 | 两个 black bowl；80 boxes -> 56 convex meshes |
| 完整 task collision geom | 191 -> 167 |
| body-local translation | `[0, 0, 0.0015942] m` |
| body mass | `0.0458997817 kg` |
| compiled mass/inertia max delta | `0` |
| candidate audit warnings | `0` |

最初只用 `density=100` 替换几何时，质量从 `0.0458998 kg` 变为 `0.0502875 kg`，约增加
9.6%，惯量也约增加 12%。这会把物理属性变化混入碰撞几何 A/B，因此正式生成器从源
MuJoCo 编译结果提取并显式冻结 mass、inertial position/orientation 和 diagonal inertia。

`+1.5942 mm` 不是通用 CoACD 参数。visual/CoACD hull 与原 40-box collision 的最低
支撑面不同；不补偿会改变碗的落稳高度和接触时序。该平移已写入 candidate manifest、
runtime metrics 和 checkpoint collision contract。

## 5. 首轮验证结果

### 5.1 结构与视觉门

- 28 个 hull 全部 watertight、convex，并由 MuJoCo 3.9.0 编译成功。
- 候选 collision 为 3,450 faces；visual mesh 为 42,522 faces；audit 为 0 warning。
- body mass、inertial center、orientation、diagonal inertia 与源模型最大差均为 0。
- MuJoCo 官方 passive viewer 的 collision/visual/overlay 检查中，碗口未被封死，内腔、
  内外壁和底部覆盖正常，未见明显穿出或会改变抓取语义的大缝。
- 视觉结论只对当前黑碗和当前参数成立，不能外推到其他资产。

三行分别为 top/oblique/side，三列分别为 collision/visual/overlay：

![黑碗 CoACD 碰撞、视觉与叠加三视角](../assets/coacd_candidates/akita_black_bowl_reference/akita_black_bowl_z15942_collision_visual_overlay_grid.png)

### 5.2 完整任务官方语义门

测试条件一致：LIBERO Spatial task 0、同一组官方 expert actions、MJWarp torque OSC、
25 physics substeps/control、CUDA Graph；每个 MJWarp world 的终态交给 CPU LIBERO
`_check_success` 裁决。

| collision 方案                 | task collision geom |      官方成功 | 结论          |
| ---------------------------- | ------------------: | --------: | ----------- |
| 原始 collision                 |                 191 |     39/40 | 正式基线；单次矩阵结果 |
| 28 hull，无平移                  |                 167 |      1/40 | 淘汰：支撑面对齐错误  |
| 28 hull，`Z=+0.0015942 m`     |                 167 | **40/40** | 唯一晋级候选      |
| threshold `0.010 m`，14 hull  |                 139 |     35/40 | 淘汰          |
| threshold `0.0075 m`，16 hull |                 143 |     34/40 | 淘汰          |
| 整任务 AABB                     |                  61 |   未作为语义候选 | 仅粗糙速度上界     |

14/16-hull 的失败主要是物体最终 XY 距离超过 LIBERO 官方 3 cm 门，不是继续调一个 Z
高度即可修复。不能为了减少 geom 数量牺牲任务语义。

schema 1 正式工具恢复后的重复验证结果：

| 门 | 结果 |
|---|---|
| CUDA Graph/eager | PASS；`qpos max error=7.451e-09`；`qvel max error=1.676e-07` |
| demo 0 | 8/8 |
| demo 1 | 8/8 |
| demo 2 | 8/8 |
| demo 3 | 8/8 |
| demo 4 | 8/8 |
| CPU LIBERO 最终裁决 | **40/40** |

### 5.3 RTX 3090 同条件 MJWarp 吞吐

统一条件：GPU 0 RTX 3090、`N=1024`、100 physics steps × 5 repeats、CUDA Graph、
`con=1024`、`jac=1600`。表中是五次中位数，单位为 bare MJWarp physics
world-steps/s。

| collision 方案 | world-steps/s | 相对原始 |
|---|---:|---:|
| 原始 collision | 199,804 | 1.000x |
| 28 hull，无平移 | 204,163 | 1.022x |
| 最终 28 hull，`Z=+1.5942 mm` | 197,054 | **0.986x** |
| 14 hull，但语义失败 | 229,507 | 1.149x |
| AABB 粗糙基线 | 368,095 | 1.842x |

结论：convex hull 数量减少并不必然提高 MJWarp 吞吐。最终 28-hull 候选与原始模型基本
持平且略低，不能宣称 CoACD 已加速 GPU rollout。CPU MuJoCo `mj_step` 在该候选上约有
2x 收益，但目标 rollout 引擎是 MJWarp，因此这个 CPU 收益不能替代 GPU 提速结论。

### 5.4 共存管线接入证据

Epoch 280 Flow checkpoint 曾使用同一 CoACD contract 完成真实 Flow + MJWarp smoke：

| 字段 | 结果 |
|---|---|
| pipeline | `flow_qwen_unet_actor+MJWarp_rollout` |
| collision | 28 hull；两个 black bowl；`Z=+0.0015942 m` |
| worlds / Graph | 16 / captured |
| policy update | 2/2 accepted；0 rejected |
| 非有限 world | 0 |
| Flow 参数变化 | `2.3283064365386963e-10`，非零 |
| 吞吐 | `64.1077 control world-steps/s` |

metrics 和 checkpoint 同时保存 asset key、index SHA、body names、part count 和
translation，resume 任一项不一致即 fail closed。该 smoke 只证明 CoACD 候选确实进入
Flow policy、MJWarp rollout、reward/reset 和反向更新同一活进程；它不是成功率训练结果，
也不能与 bare physics 的 197,054 world-steps/s 直接比较。

## 6. 跨机器复现边界

LXC 使用同一官方 wheel、输入、scale、参数和 seed 0 现场重算后，仍得到 28 hull、
1,781 vertices、3,450 faces，28 个 part SHA 的 multiset 与本机完全相同，但 part 返回
顺序不同。因此：

- 固定版本、参数和 seed 可复现本次几何集合；
- 不能保证跨机器生成字节相同的 part 编号和 `index.json`；
- 正式 checkpoint 必须绑定并携带通过语义门的完整不可变 artifact；
- 不允许现场重算后仅因参数相同就恢复他人的 checkpoint。

曾实验 schema 2：规范化 hull 表示并按 geometry SHA 排序。它实现了双端序列化一致：

| 校验项 | 双端一致值 |
|---|---|
| normalized manifest | `b28e181a2628b3ecb5e89f3d44d3e61145d402d30211c6fb0da5d3b10d50dd96` |
| ordered OBJ aggregate | `dd5b9df72e243e3ae906767bf1d9288f9ea57a91696f1a578ae5cd686576515c` |
| geometry aggregate | `156687317ef375855d994e51ab681297cc544c854ecaf50bdcaf44cc651ad0cc` |

但 schema 2 在相同动态门中只有 `39/40`，demo 4 为 `7/8`，因此被否决。正式工具已恢复
schema 1；schema 2 代码和产物保留为失败证据，没有删除。

当前双端 schema 1 工具文件 SHA256（含 node50 显式实验 opt-in）：

```text
52bc5a51ca33399be281bb3318c6beb1ea4a266a31bc2f482345418c109e58e0  coacd_asset_pipeline.py
24b5fddfb017457ba86c2aec4a3b754a12267b19308b9e5ff53e55dfab8ea88e  mjcf_coacd_candidate.py
95c7ac2bae30c79cbcc60d0919c6266742f7a5e0073d594ffcdd43333b9c2c49  test_coacd_asset_pipeline.py
70a6002153d752a4c47235f6ecab85ea1f1b42af06952d7132bf3cbdc9205541  test_mjcf_coacd_candidate.py
```

## 7. 代码与产物清单

### 7.1 CoACD 自有代码

| 路径 | 作用 |
|---|---|
| `$PROJECT_ROOT/scripts/coacd_asset_pipeline.py` | 批量/递归分解、原子输出、manifest 与 SHA 记录 |
| `$PROJECT_ROOT/scripts/mjcf_coacd_candidate.py` | 独立候选生成、part SHA 校验、编译属性冻结 |
| `$PROJECT_ROOT/scripts/mjcf_collision_audit.py` | collision/visual 审计与 MuJoCo passive viewer |
| `$PROJECT_ROOT/scripts/test_coacd_asset_pipeline.py` | 分解、凸性/闭合性、manifest、拒绝覆盖测试 |
| `$PROJECT_ROOT/scripts/test_mjcf_coacd_candidate.py` | 候选、源文件不变、编译、质量/惯量测试 |
| `$PROJECT_ROOT/scripts/test_mjcf_collision_audit.py` | audit 和 viewer group 测试 |
| `$PROJECT_ROOT/requirements-assets.txt` | 隔离的资产工具依赖 |

### 7.2 共存管线接入点

| 路径 | 与 CoACD 的关系 |
|---|---|
| `$PROJECT_ROOT/scripts/warp_vec_bench.py` | 完整任务内存 override 和同条件吞吐 A/B |
| `$PROJECT_ROOT/scripts/test_warp_torque_osc_graph.py` | 同 collision contract 的 Graph/eager 门 |
| `$PROJECT_ROOT/scripts/test_warp_torque_osc_libero.py` | MJWarp expert replay + CPU LIBERO 官方裁决 |
| `$PROJECT_ROOT/scripts/flow_mjwarp_ppo.py` | Flow 在线更新读取同一 asset contract |
| `$PROJECT_ROOT/scripts/run_flow_mjwarp_ppo_monitored.sh` | CoACD 默认关闭；启用时强制 expert gate |
| `$PROJECT_ROOT/scripts/README_warp.md` | 对外使用和不可变 artifact 规则 |

### 7.3 首轮 28-hull 与历史实验产物

```text
本机首轮 28-hull artifact：
results/
  coacd/akita_black_bowl_t005_h32_seed0/
  akita_black_bowl_candidate_z15942_manifest.json
  akita_black_bowl_candidate_z15942_audit.json
  akita_black_bowl_coacd_overlay_z15942_viewer.png
  akita_black_bowl_z15942_collision_visual_overlay_grid.png

LXC 首轮 28-hull artifact：
$ARTIFACT_ROOT/coacd/akita_black_bowl_t005_h32_seed0/

关键归档 SHA256：
ba043936d1a053c158b99035a6b1616361dff480d15b0fa1679b071ca395672f  正式 index.json
b324c1f194f5bdea1a237757f1a97a73080003fd665601d1ce190bea6f44fc09  candidate manifest
e2b2f067e2e51431cf08a9a55d93e412665ff2cba5336e510d66db439f3e0770  candidate audit

保留的跨机器/失败实验：
$ARTIFACT_ROOT/coacd/akita_black_bowl_t005_h32_seed0_lxc_regen_20260716/
双端 coacd/*schema2*20260716
$PROJECT_ROOT/scripts/*.schema2_rejected_20260716_1808utc
```

## 8. 复现命令

### 8.1 环境与快速测试

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft
cd ~/openvla-oft

python -m py_compile \
  scripts/coacd_asset_pipeline.py \
  scripts/mjcf_coacd_candidate.py \
  scripts/mjcf_collision_audit.py \
  scripts/test_coacd_asset_pipeline.py \
  scripts/test_mjcf_coacd_candidate.py \
  scripts/test_mjcf_collision_audit.py

python scripts/test_coacd_asset_pipeline.py
python scripts/test_mjcf_coacd_candidate.py
python scripts/test_mjcf_collision_audit.py
```

### 8.2 生成分解与独立候选

```bash
COACD_OUT=/tmp/akita_black_bowl_coacd
CANDIDATE_OUT=/tmp/akita_black_bowl_coacd_candidate

python scripts/coacd_asset_pipeline.py \
  --input LIBERO/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.obj \
  --output-root "$COACD_OUT" \
  --scale 0.7 0.7 0.7 \
  --threshold 0.071570370225 --max-convex-hull 15 \
  --mcts-max-depth 5 --mcts-nodes 40 --mcts-iterations 250 \
  --pca --decimate --max-ch-vertex 64 --seed 0

python scripts/mjcf_coacd_candidate.py \
  --mjcf LIBERO/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.xml \
  --coacd-output "$COACD_OUT" \
  --output-root "$CANDIDATE_OUT" \
  --body object --collision-group 0 \
  --translation 0 0 0.0015942

python scripts/mjcf_collision_audit.py \
  --mjcf "$CANDIDATE_OUT/akita_black_bowl.xml" \
  --json /tmp/akita_black_bowl_candidate_audit.json
```

### 8.3 查看 collision、visual 和 overlay

需要桌面显示；窗口中按 `1/2/3` 切换 collision/visual/overlay：

```bash
CANDIDATE_OUT=/tmp/akita_black_bowl_coacd_candidate
MUJOCO_GL=glfw python scripts/mjcf_collision_audit.py \
  --mjcf "$CANDIDATE_OUT/akita_black_bowl.xml" \
  --viewer --mode overlay
```

### 8.4 正式 Graph、语义和吞吐门

以下命令先校验已晋级 artifact 的 index SHA，避免误用现场重算目录：

```bash
cd $PROJECT_ROOT
source $PROJECT_ROOT/miniconda3/etc/profile.d/conda.sh
conda activate flowmatch-qwen
export MUJOCO_GL=egl
export PYTHONPATH="$PWD/scripts:$PWD/LIBERO:${PYTHONPATH:-}"

COACD_OUT=$ARTIFACT_ROOT/coacd/akita_black_bowl_normt07157_h15_d5_n40_i250_pca_seed0_20260717
EXPECTED_INDEX_SHA=91e61ae67bc18d2c4a0855dd8454fbd1ee26d4bcc1ab45d4bb40dc71eb297957
ACTUAL_INDEX_SHA=$(sha256sum "$COACD_OUT/index.json" | awk '{print $1}')
test "$ACTUAL_INDEX_SHA" = "$EXPECTED_INDEX_SHA" || {
  echo "refusing unqualified CoACD artifact: $ACTUAL_INDEX_SHA" >&2
  exit 1
}
BODIES=(akita_black_bowl_1_main akita_black_bowl_2_main)

python scripts/test_warp_torque_osc_graph.py --device cuda \
  --coacd_output "$COACD_OUT" --coacd_bodies "${BODIES[@]}" \
  --coacd_translation 0 0 0.0015942

python scripts/test_warp_torque_osc_libero.py --device cuda --cuda_graph \
  --worlds 8 --demo_ids 0,1,2,3,4 --require_all \
  --coacd_output "$COACD_OUT" --coacd_bodies "${BODIES[@]}" \
  --coacd_translation 0 0 0.0015942

python scripts/warp_vec_bench.py --worlds 1024 --steps 100 --repeats 5 \
  --con 1024 --jac 1600 \
  --coacd_output "$COACD_OUT" --coacd_bodies "${BODIES[@]}" \
  --coacd_translation 0 0 0.0015942
```

## 9. 学长建议参数复验（2026-07-17）

### 9.1 参数解释与实验矩阵

学长建议关闭 real metric、把 hull 限制到 10--20、增加 MCTS 搜索开销并开启 PCA。
关闭 real metric 后，原 `0.005` 不再表示 5 mm，而且低于上游推荐的 normalized
threshold 范围 `0.01--1`。为避免同时改变单位和实际容差，主矩阵使用 CoACD 1.0.11
源码中的等效换算：

```text
0.005 * 2 / 0.1117781 * 0.8 = 0.071570370225
```

主矩阵固定：`real_metric=False`、`threshold=0.071570370225`、`depth=5`、
`iterations=250`、`nodes=50`、PCA on、seed 0、decimate on、每 hull 最多 64 vertices，
分别测试 cap 10/15/20。上游 README 记录的 `mcts_nodes` 范围是 10--40，因此 node50
通过显式 `--allow-experimental-mcts-nodes` 才可运行，并始终输出实验性警告；另做
node40 正式范围对照。还补了一组官方默认 normalized threshold `0.05` 对照。

| 配置 | parts | faces | 离线耗时 | cap 后最大 concavity |
|---|---:|---:|---:|---:|
| `t=.07157,h10,d5,n50,i250,pca` | 10 | 1,236 | 84.26 s | 0.16713 |
| `t=.07157,h15,d5,n50,i250,pca` | 15 | 1,844 | 83.16 s | 0.10561 |
| `t=.07157,h20,d5,n50,i250,pca` | 20 | 2,460 | 82.92 s | 0.09356 |
| `t=.07157,h15,d5,n40,i250,pca` | 15 | 1,854 | 79.62 s | **0.08372** |
| `t=.05,h15,d5,n50,i250,pca` | 15 | 1,848 | 101.64 s | 0.12171 |

五组都因 hull cap 被迫合并到 threshold 以上。更大的 node 数没有单调改善结果：node40
对照的最终最大 concavity 比 node50 更低，离线耗时也更少。

### 9.2 PCA 坐标与视觉检查

CoACD 1.0.11 上游源码在返回 parts 前执行 `RevertPCA(rot)` 和 `Recover(bbox)`。实测
10/15/20-hull 输出相对原输入的 union center 偏移都小于 `0.12 mm`，XYZ extents 保持
约 `112 x 112 x 53 mm`，没有 Z/X/Y 轴交换或整体旋转残留。

当前最优 node40 15-hull 候选的 top/oblique/side × collision/visual/overlay 图如下。碗口
保持开放，collision 与 visual 的中心、轴向和外轮廓一致；15 hull 的拼接面和局部重叠
比 28 hull 更粗，但未见大 hull 横跨碗口或明显穿出外壁，视觉门 PASS。该结论只适用于
当前黑碗。

![15-hull PCA 候选三视角](../assets/coacd_candidates/akita_black_bowl_reference/akita_black_bowl_h15_n40_pca_z15942_collision_visual_overlay_grid.png)

### 9.3 支撑平移与官方成功率

新 hull 的最低 Z 为 `-0.55071 mm`。按原 40-box 几何最低点严格对齐时需要
`Z=+2.14071 mm`；旧经验值为 `Z=+1.5942 mm`。两者均实测，不能仅凭静态 bounds 决定。

| 配置 | `Z=1.5942 mm` | `Z=2.14071 mm` |
|---|---:|---:|
| 10 hull，node50 | **38/40** | 36/40 |
| 15 hull，node50 | **40/40** | 40/40 |
| 20 hull，node50 | 38/40 | **40/40** |
| 15 hull，node40 | **40/40** | 未重复；旧值已晋级 |
| threshold `.05`，15 hull，node50 | **40/40** | 未重复 |

选中 node40 15-hull + `Z=1.5942 mm` 后又以 `--require_all` 重跑，五条 demo 均为
`8/8`，CPU LIBERO 最终裁决再次为 `40/40`。Graph/eager 门 PASS；该配置的误差为
`qpos=2.980e-07`、`qvel=5.980e-05`。

### 9.4 MJWarp 吞吐

统一条件仍为 RTX 3090、`N=1024`、100 physics steps × 5 repeats、CUDA Graph、
`con=1024/jac=1600`。主矩阵单轮结果：

| 配置 | 成功率 | world-steps/s | 相对同轮原始 `206,507/s` |
|---|---:|---:|---:|
| 10 hull node50，`Z=1.5942 mm` | 38/40 | 230,042 | 1.114x |
| 10 hull node50，`Z=2.14071 mm` | 36/40 | 218,754 | 1.059x |
| 15 hull node50，`Z=1.5942 mm` | 40/40 | 231,749 | 1.122x |
| 15 hull node50，`Z=2.14071 mm` | 40/40 | 213,203 | 1.032x |
| 20 hull node50，`Z=1.5942 mm` | 38/40 | 232,593 | 1.126x |
| 20 hull node50，`Z=2.14071 mm` | 40/40 | 209,203 | 1.013x |
| threshold `.05`，15 hull node50，旧 Z | 40/40 | 229,359 | 1.111x |

对原始、15-hull node40 和 15-hull node50 又进行了三轮交错复测；每个日志内部仍取
5 个 timing windows 的中位数：

| 配置 | round 1 | round 2 | round 3 | 跨轮中位 | 相对原始 |
|---|---:|---:|---:|---:|---:|
| 原始 collision | 207,383 | 206,785 | 206,510 | **206,785** | 1.000x |
| 15 hull node40，旧 Z | 242,165 | 242,018 | 242,478 | **242,165** | **1.171x** |
| 15 hull node50，旧 Z | 231,664 | 232,154 | 231,008 | **231,664** | 1.120x |

三轮范围很窄，17.1% 收益不是单轮顺序噪声。node40 同时具有更低 concavity、更短离线
耗时、完整 `40/40` 和更高 MJWarp 吞吐，因此优于请求的超文档 node50。

### 9.5 当前晋级 artifact

```text
参数：real_metric=False, threshold=0.071570370225,
      max_convex_hull=15, mcts_depth=5, mcts_nodes=40,
      mcts_iterations=250, pca=True, seed=0,
      translation=[0,0,0.0015942]

本机：assets/mujoco_warp/coacd/
      akita_black_bowl_normt07157_h15_d5_n40_i250_pca_seed0_20260717/
LXC： $ARTIFACT_ROOT/coacd/
      akita_black_bowl_normt07157_h15_d5_n40_i250_pca_seed0_20260717/

index SHA256 = 91e61ae67bc18d2c4a0855dd8454fbd1ee26d4bcc1ab45d4bb40dc71eb297957
```

独立候选、audit、完整 Graph/expert/benchmark/recheck 日志和 overlay 图均已同步到
`assets/mujoco_warp/candidates/` 与 `assets/mujoco_warp/results/`。原 28-hull artifact、
全部 node50/threshold/平移失败与对照产物仍保留，没有覆盖或删除。

## 10. 待对齐问题与后续建议

1. 新 15-hull 候选已在当前 task 上同时获得 `40/40` 和稳定 `1.171x`；下一门应是使用
   当前 Flow checkpoint 做同 asset contract 的真实 Flow+MJWarp smoke/长时稳定验证，
   而不是继续只调黑碗的分解参数。
2. 下一轮更适合选择 collision 复杂、在真实 MJWarp profile 中占时明显的其他资产，而
   不是无差别批量分解。每个资产都必须独立做 scale、support alignment、视觉、属性、
   Graph、官方语义和吞吐门。
3. 当前已经有三轮稳定 17.1% 正收益，但仍需与学长确定推广到默认资产集时是否要求
   多任务、多初态或真实策略 rollout 的最低增益和重复次数。
4. schema 2 已证明字节确定性可以实现，但现有实现导致 `39/40`，不得晋级。若继续研究
   确定性，必须先解释接触数值分岔，并重新达到完整 `40/40`。
5. 公开发布前需要确认 LIBERO 派生 collision OBJ 的分发许可。若不能分发，只能让使用者
   本地生成、完成全套门并冻结自己的 artifact；该 artifact 不能用于恢复其他 SHA 的
   checkpoint。

因此当前建议是：把新 15-hull artifact 作为黑碗的首选 CoACD 候选进入下一阶段真实
Flow+MJWarp 验收；在该门通过前仍不把全项目默认从原始 collision 静默切换过去。

截至 2026-07-17，本轮 LXC 已暂时不可达，因此真实 Flow+MJWarp smoke 尚未启动；这是
网络前置条件未满足，不是候选运行失败。生成、编译、属性、PCA/视觉、Graph、40-world
官方语义和三轮 bare physics 吞吐结果均已完成并在本机归档。恢复连接后只需执行下面
这一项，不需要重跑或覆盖前述资产矩阵：

```bash
cd $PROJECT_ROOT
test "$(sha256sum $ARTIFACT_ROOT/coacd/akita_black_bowl_normt07157_h15_d5_n40_i250_pca_seed0_20260717/index.json | awk '{print $1}')" = \
  91e61ae67bc18d2c4a0855dd8454fbd1ee26d4bcc1ab45d4bb40dc71eb297957

PYTHON=$PROJECT_ROOT/miniconda3/envs/flowmatch-qwen/bin/python \
FLOW_ROOT=$FLOW_REPO \
CHECKPOINT=$FLOW_REPO/checkpoints/libero/unet_qwen/cp-qwen_lora-latest.pth \
GPU=0 WORLDS=16 PREFLIGHT_WORLDS=8 ITERS=1 \
RUN_DEMO_GATE=1 DEMO_WORLDS=8 DEMO_IDS=0,1,2,3,4 \
COACD_OUTPUT=$ARTIFACT_ROOT/coacd/akita_black_bowl_normt07157_h15_d5_n40_i250_pca_seed0_20260717 \
COACD_BODIES="akita_black_bowl_1_main akita_black_bowl_2_main" \
COACD_TRANSLATION="0 0 0.0015942" \
RUN_TAG=coacd15_normt07157_d5_n40_i250_pca_flow_smoke_20260717 \
bash scripts/run_flow_mjwarp_ppo_monitored.sh
```
