# vendored/ 血缘说明（F0）

`probe_batch.py` 与 `run_cpu_sweep.py` 调用的两个纵向模块**按字节原样**放在这里，
没有做任何修改（`sha256sum` 见下）。

| 文件 | 字节 | sha256 | 来源路径（LXC 只读工作副本） |
|---|---:|---|---|
| `vendored/grasp_harness.py` | 20254 | `fa7cf9713bb3f8d9b8796e2187930dee4542c05c8888055d77b02c21d03191ed` | `<lxc>/a07_testrepo/pipeline/env/grasp_harness.py` |
| `vendored/physics_acceptance.py` | 17094 | `ac3afdfaeedb5e13da8612df1d1daf7df5dab2a3a3180f18d9cd398e5e157da5` | `<lxc>/a07_testrepo/pipeline/env/physics_acceptance.py` |

## 为什么要 vendored（而不是 import 仓库里的）

1. **`grasp_harness.py` 不在横向仓库里**：`git log --all -- pipeline/env/grasp_harness.py`
   为空，两台机器的 `pipeline/env/` 都没有这个文件（`physics_acceptance.py` 有）。
   它只存在于 LXC 上同事的只读工作副本里，而且**有两个不同版本**：

   | 版本 | 字节 | sha256 | 特征 |
   |---|---:|---|---|
   | `<lxc>/a07_testrepo/pipeline/env/grasp_harness.py` | 20254 | `fa7cf971…` | `<inertial>` 支持 `fullinertia`；`cavity_check` 的探针起点改用 `cavity_floor_z` 的轴心（修掉了探针自身偏移被算进物体的缺陷） |
   | `<lxc>/pr3wt/pipeline/env/grasp_harness.py` | 18715 | `cf02d792…` | 旧版：只认 `diaginertia`；探针从网格原点落下 |

   本卡取了 **a07 那一版**：它的 docstring 与卡内描述逐条对应（18 位姿网格、`SETTLE/CLOSE/LIFT/HOLD = 600/400/500/400`、`DT=0.002`、三个负对照 `no_hulls/frictionless/wide_gap`），
   且包含 pr3wt 版没有的两处修复。**两个 sha 都写进回件，请规划方确认哪一版是规范版本。**

2. **仓库里的 `physics_acceptance.py` 是同事那份的子集**：仓库版
   `pipeline/env/physics_acceptance.py` 的 sha256 是
   `4a2cb39f49fbd29739ec2cbdd1c7cd5ebfa06ecf278e324428f37416f91d6efe`，
   与同事版的差异只有两处**新增**：`NOT_APPLICABLE` 常量与 `cavity_floor_z()` 函数
   （`diff` 共 85 行，全部是 `>` 侧新增）。而 `grasp_harness.py` 的 import 里需要
   `NOT_APPLICABLE` 与 `cavity_floor_z`，所以仓库版无法满足 harness。判定谓词本身
   （`grasp_outcome` / `cavity_depth_error` / `contained_and_supported` …）两边逐字节相同。

3. 因此这里的做法是：**两件都按原样 vendored、import 它们**，不复制任何函数体、
   不改判定谓词。`grasp_harness` 的常量与阶段时序全部从模块读取
   （`DT/SETTLE/CLOSE/LIFT/HOLD/LIFT_M/AZIMUTHS_DEG/HEIGHT_FRACTIONS`）。

## 与卡内描述的差异（写进回件的「发现的问题」）

- 卡里写 `pipeline/env/grasp_harness.py`（只读、不改）在我们仓库里并不存在；
  它只在 LXC 的同事工作副本里，且有两个候选版本。本卡按上面的理由选了 a07 版，
  并在回件里请规划方确认。
