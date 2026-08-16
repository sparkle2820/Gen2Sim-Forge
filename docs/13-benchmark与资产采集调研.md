# 13 · benchmark 与资产采集调研：七个一级来源的许可、血缘与可达性

> ⚠️ **判据轴写错了，见 [`14-横向覆盖与几何血缘.md`](14-横向覆盖与几何血缘.md)。**
> 本文把**许可**放在核实清单首位（那是派任务时清单顺序写错造成的），
> 于是覆盖增量和几何血缘这两个真正的决策轴被压成了脚注。
> **本文的事实仍然有效，用于查证；采集决策请用 docs/14。**
> 许可只在**对外分发**时是门，不参与「收不收」的排序。
>
> 2026-08-15。对提案的第一批七个来源逐条回溯**一手来源**（官方仓库、其 LICENSE 文件、
> 官方文档、作者论文、官方资产清单），不使用二手博客。
>
> **本文的判据**（由 `CONTEXT.md` 与本管线的性质决定）：一个资产对本管线有用，
> 当且仅当它能到达 **MuJoCo/MJCF 表示**并带**可用的碰撞几何**。因此每个来源只问三件事：
>
> | | 问题 |
> |---|---|
> | **(a) 法务** | 能不能**再分发**，还是只能指向上游？ |
> | **(b) 格式** | 有没有 MJCF/URDF 路径，还是锁死在别的模拟器？ |
> | **(c) 增量** | 带来**新几何**，还是我们已有东西的换皮？ |
>
> ⚠️ **术语边界**：本文讨论的是**外部资产来源**。它们**不是** `CONTEXT.md` 定义的
> 语料 / 数据集 / 演示 / 上游参照中的任何一个 —— 那四个词专指本项目自己的四种产物。
> DATA 层那些真实轨迹，在本仓库的语言里是**别人的演示**，不是我们的语料。
> 本文一律用「资产来源」「上游资产」。

---

## 0. 结论摘要（先看这个）

1. **七个里只有 YCB 一个有干净、明确、可再分发的资产许可**（CC BY 4.0，一手可查）。
2. **LIBERO 自己的资产许可从未被声明过** —— 论文的 NeurIPS checklist 原文写着
   「Did you mention the license of the assets? **[N/A]**」，而仓库里躺着 17 组
   `turbosquid_objects/`。这是本次调研**最需要决策的一条**（§2.1）。
3. **RoboCasa 的「Assets: CC BY 4.0」在原理上覆盖不了它自己的上游** ——
   对象来自 Objaverse，而 Objaverse 是**逐对象异构许可**，其中约 7.7 万个是 **NC/SA**（§2.4）。
4. **提案的 OVERLAY 层有两个是错的**：LIBERO-plus 和 SIMPLER **都新增几何**，
   MimicGen 也新增了一点并且是 **NVIDIA 非商业许可**（§4.3）。
5. **RLBench 不是宽松许可** —— 是 Imperial College 的自定义协议，明文限定非商业/学术（§4.1）。
6. **RoboCasa365 是真的**（同一仓库的 v1.0），**DexJoCo 也是真的**且 MIT + MuJoCo 原生，
   值得从 P2 提级（§4.2、§5）。

---

## 1. Tier 1 总表

许可一列按「代码 / 资产」分开写 —— 这七个里有五个两者不同。

| 来源 | 代码许可 | **资产许可** | 上游几何血缘 | 模拟器/格式 | 铰接 | 规模 | 碰撞几何 |
|---|---|---|---|---|---|---|---|
| **LIBERO** | MIT | ⚠️ **未声明**（论文 checklist 填 N/A）；README 的 CC BY 4.0 指演示数据 | **全部再打包**：HOPE 14 / 扫描件 11 / **TurboSquid 17** | **MJCF 原生**（robosuite/MuJoCo） | ✅ 19 个 MJCF | 130 任务 / 4 套 | ✅ **XML 内联 box 基元分解** |
| **robosuite** | **MIT**（Stanford SVL + UT RPL） | 同 MIT | 自建极少量 | **MJCF 原生** | 仅 door / door_lock | **16 个对象 XML** | ⚠️ 单 mesh geom → MuJoCo 取**凸包** |
| **VLABench** | ⚠️ MIT，但 `LICENSE.txt` 的版权行是 **`Copyright (c) 2024 simpler-env`** | ❌ **无** —— 资产在 **Google Drive**，无许可、无清单 | 再打包：Objaverse + RoboCasa + Tripo.ai 生成 + 「网上 3D 模型站」 | **MuJoCo 3.2.2 + mjx + dm_control**，`obj2mjcf` | ⚫ 未声明 | 100 类任务 / **2164 对象 / 163 类** | ⚫ 未核实 |
| **RoboCasa / RoboCasa365** | MIT © 2026 RoboCasa Team | ⚠️ README 声明 **CC BY 4.0**，但**覆盖不了 Objaverse 的 NC/SA 部分** | **Objaverse + Luma.ai 文生 3D（2509 中 1592 个是 AI 生成）** | **MJCF 原生**（robosuite v1.5 / MuJoCo） | ✅ 家电被切成铰接实体（微波炉门、灶台旋钮） | v1.0：**365 任务 / 2500+ 场景 / 3200+ 对象 / 600h+1600h 演示** | ⚫ 论文未述 |
| **RoboTwin 2.0** | MIT © 2025 Tianxing Chen | 同仓库 MIT（资产另行下载） | ⚫ 论文未述 | ❌ **SAPIEN**（`import sapien.core`），**无 MuJoCo 路径** | ⚫ | **731 实例 / 147 类**，50 双臂任务，5 本体，10 万+轨迹 | ⚫ |
| **YCB** | MIT | ✅ **CC BY 4.0**（官方数据站原文） | ✅ **自己产出几何**（BigBIRD 扫描台 + Google 扫描仪） | ❌ OBJ/PLY + OpenRAVE Kinbody，**无 MJCF/URDF** | ❌ | ~77 对象，每个 600 RGB + 600 RGBD + 多分辨率网格 | ❌ **只有视觉网格 → 必须跑 CoACD** |
| **PartNet / PartNet-Mobility** | — | ❌ **非商业**（PartNet 走 ShapeNet 注册与条款；PN-M 走 SAPIEN ToU） | PartNet ← ShapeNet；**PN-M ← 3D Warehouse**，按 ShapeNet 方式组织 | **URDF**（PN-M）；无一方 MJCF | ✅ **PN-M：14,068 可动部件，树状关节** | PartNet 573,585 部件 / 26,671 模型 / 24 类；**PN-M 2,346 模型 / 46 类** | ✅ **PN-M 已做凸分解** |

---

## 2. 逐源笔记

### 2.1 LIBERO —— 资产许可是一个**空洞**，而且里面有 TurboSquid

代码 LICENSE 是干净的 MIT（[LICENSE](https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/master/LICENSE)）。
问题在资产。仓库 `libero/libero/assets/` 下的实际目录（[GitHub API 实查](https://api.github.com/repos/Lifelong-Robot-Learning/LIBERO/contents/libero/libero/assets)）：

| 目录 | 数量 | 上游 |
|---|---|---|
| `stable_hope_objects/` | 14 | HOPE（Household Objects for Pose Estimation） |
| `stable_scanned_objects/` | 11 | 扫描件（akita_black_bowl、chefmate_8_frypan、plate…—— **正是本项目 CoACD 那 41 个资产的来源**） |
| **`turbosquid_objects/`** | **17** | **TurboSquid —— 商业 3D 模型市场** |
| `articulated_objects/` | 19 MJCF | 微波炉、冰箱、橱柜、水龙头、灶台、窗 |

而 LIBERO 的 NeurIPS 2023 论文 checklist 原文（[NeurIPS proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c3c666820ea055a77726d66fc7d447f-Paper-Datasets_and_Benchmarks.pdf)，第 4 节）：

> 4. If you are using existing assets…
> (a) If your work uses existing assets, did you cite the creators? **[Yes]**
> (b) **Did you mention the license of the assets? [N/A]**

> ❌ **所以「LIBERO 是 MIT / CC BY 4.0，可以随便用」这个读法是错的。**
> README 里的 CC BY 4.0 指的是**演示数据集**；**网格的许可作者自己就没写**。
> 而 `turbosquid_objects/` 这 17 组来自一个**商业市场**，其标准协议通常
> **禁止把模型本身作为独立资产再分发**。
>
> ⚠️ **这不是「LIBERO 不能用」** —— 用它跑评测、发论文，学术界已经这么做了几年。
> 这是「**我们不能把这些网格再分发出去**」。对本管线的直接后果：
> CoACD 产物如果包含或可反推原网格，**只能指向上游让用户自己下载**，不能入库。

**碰撞几何（实查 MJCF，对本管线最相关的一条）**：LIBERO 的碰撞**不是**网格，
是**内联在 XML 里的 box 基元分解**。以
[`moka_pot.xml`](https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/master/libero/libero/assets/turbosquid_objects/moka_pot/moka_pot.xml) 为例：

- 视觉：`type="mesh"` 指向 `visual/*_vis.msh`，且 **`contype="0" conaffinity="0" group="1"`** —— 纯视觉，不参与碰撞
- 碰撞：**15 个 `type="box"` 的 `group="0"` geom**
- `akita_black_bowl.xml` 同构，约 **40 个 box**

`*_col.obj` 文件确实也在目录里，但**加载路径用的是 box**。
📌 这解释了本仓库 `docs/03` 里 CoACD 替换会改变 bare 吞吐的原因 ——
被替换掉的基线不是「一个凸包」，是**几十个 box 基元**。

---

### 2.2 robosuite —— 是框架，几乎不是资产来源

[LICENSE](https://raw.githubusercontent.com/ARISE-Initiative/robosuite/master/LICENSE)：MIT，
版权方 "Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab"，
另含 Apache-2.0 的 DeepMind MuJoCo 部分实现。**七个里许可最干净的代码库。**

但作为**资产来源**它几乎是空的 ——
[`robosuite/models/assets/objects/`](https://api.github.com/repos/ARISE-Initiative/robosuite/contents/robosuite/models/assets/objects)
只有 **16 个 XML**（bottle / bread / can / cereal / lemon / milk / 方螺母 / 圆螺母 /
plate-with-hole / door / door_lock）加 32 个网格文件。

碰撞：[`can.xml`](https://raw.githubusercontent.com/ARISE-Initiative/robosuite/master/robosuite/models/assets/objects/can.xml)
里**同一个 mesh geom 既做视觉又做碰撞**（`group="0"`，无独立碰撞体）
→ MuJoCo 按**凸包**处理，**没有凸分解**。

> **裁决**：robosuite 应当被当作**格式与运行时的参照**（它定义了 LIBERO / RoboCasa 共用的
> MJCF 对象约定：`bottom_site` / `top_site` / `horizontal_radius_site`），
> **不是资产采集对象**。提案把它列进「资产来源」第一批，属于分类错误。

---

### 2.3 VLABench —— MuJoCo 原生，但**法务上是七个里最差的**

**好消息**：它是七个里除 LIBERO/RoboCasa 外唯一的一手 MuJoCo 路径。
[`requirements.txt`](https://raw.githubusercontent.com/OpenMOSS/VLABench/main/requirements.txt) 实证：

```
mujoco == 3.2.2
mujoco-mjx == 3.2.2
dm_control == 1.0.22
```

论文（[arXiv:2412.18194](https://arxiv.org/html/2412.18194v1)）说对象「converted to MJCF format
using the **obj2mjcf** tool」，规模 **2,164 对象 / 163 类**，100 类任务。

**坏消息，三条，都在法务上**：

1. **`LICENSE.txt` 的版权行是别人的**：
   [原文](https://raw.githubusercontent.com/OpenMOSS/VLABench/main/LICENSE.txt) 首两行是
   `MIT License` / `Copyright (c) 2024 **simpler-env**` —— 这是从 SIMPLER 仓库整份拷来的。
   一份版权方写着另一个项目的 MIT，对**代码**大概率仍可推定为宽松，
   但它说明这个仓库**没有做过许可审查**。
2. **资产根本不在仓库里**：
   [`scripts/download_assets.py`](https://raw.githubusercontent.com/OpenMOSS/VLABench/main/scripts/download_assets.py)
   是 `gdown` 从两个 **Google Drive** 链接拉 `obj.zip` / `scene.zip`。
   **无版本、无校验、无许可文件、无逐资产清单。**
3. **上游血缘本身就带 NC 风险**：论文自述对象来自
   ① Objaverse ② 「inherited some annotated assets from RoboCasa」
   ③ Tripo.ai 文生/图生 3D ④「carefully gathered … from **online 3D model sites**」。
   第 ④ 项没有任何来源与许可记录。

> **裁决**：作为**方法参照**（obj2mjcf 流水线、MJCF 任务组织方式）价值高；
> 作为**资产来源**，在有人补上逐资产许可清单之前，**不可采**。
> 📌 而且它的对象大量继承自 Objaverse 和 RoboCasa —— 按判据 (c)，**增量存疑**。

---

### 2.4 RoboCasa / RoboCasa365 —— 厨房固件是**可复用的 MJCF**，但资产许可声明过宽

**先澄清版本关系**（提案问的「RoboCasa365 是否是独立发布」）：
[releases 页](https://github.com/robocasa/robocasa/releases) 显示两者是**同一个仓库**：

| 版本 | 日期 | 内容 |
|---|---|---|
| v0.2 | 2024-02-17 | 原始 RoboCasa：120 场景 / 2500+ 对象 / 100 任务 |
| **v1.0** | **2026-02-18** | **RoboCasa365**：365 任务 / 2500+ 场景 / 3200+ 对象 |

RoboCasa365 另有独立论文（[arXiv:2603.04356](https://arxiv.org/abs/2603.04356)，ICLR 2026）。
**不是两个项目，是同一仓库的两个 tag。**

**✅ 提案问题「厨房固件是可复用资产，还是烘死在场景文件里？」—— 是可复用资产，实证两条**：

1. 仓库里有独立的
   [`robocasa/models/assets/fixtures/`](https://api.github.com/repos/robocasa/robocasa/contents/robocasa/models/assets/fixtures)，
   下辖 `accessories / cabinets / counters / handles / **fixture_registry**`。
   `fixture_registry/` 是 **47 个 YAML**（`microwave.yaml`、`fridge_french_door.yaml`、
   `stove.yaml`、`dishwasher.yaml`…），`cabinets/` 里是 **MJCF**
   （`cabinet_hinge.xml`、`cabinet_single.xml`、`drawer.xml`、`panel.xml`）。
2. RoboCasa365 论文原话：固件与家电共 **"456 instances spanning 12 categories"**，
   且 **"modeled using the same format as RoboCasa, as MJCF objects with annotations of the regions"**。

原始 RoboCasa 论文（[arXiv:2406.02523](https://arxiv.org/html/2406.02523v1)）进一步说明铰接：

> "Our postprocessing operation involves **segmenting appliances into articulated entities**,
> for example, segmenting the door of a microwave and the knobs on a stove."

→ **这是七个来源里对本管线最直接可用的铰接家具/家电来源。**

**⚠️ 但资产许可的声明是过宽的。** README 写
「Code: MIT License / **Assets and Datasets: CC BY 4.0**」，
而同一篇论文写对象来源：

> "We gather object assets from two sources, **the Objaverse dataset and Luma.ai**,
> an online text-to-3D service."

2,509 个对象里 **1,592 个是 Luma.ai 文生 3D**，其余来自 Objaverse。而 Objaverse
（[官方 HF 卡片](https://huggingface.co/datasets/allenai/objaverse/blob/main/README.md)）：

> "The use of the dataset as a whole is licensed under the **ODC-By v1.0** license.
> **Individual objects in Objaverse are all licensed as creative commons distributable objects**"

逐对象分布：CC-BY 4.0 **721K** / CC-BY-**NC** 4.0 **25K** / CC-BY-**NC-SA** 4.0 **52K** /
CC-BY-**SA** 4.0 16K / CC0 3.5K。

> ❌ **一个下游项目不能把上游的 CC-BY-NC / CC-BY-SA 对象重新声明为 CC BY 4.0。**
> NC 不允许商业使用、SA 要求传染性同许可，两者都不能被单方面放宽。
> RoboCasa 的 CC BY 4.0 对**它自己新建的部分**（固件 MJCF、Luma.ai 生成件、场景布局）
> 是可信的；对 **Objaverse 派生的那部分**是**不可能成立**的，除非他们逐对象过滤只留了
> CC-BY/CC0 —— **论文和 README 都没说他们做过这个过滤**。
>
> 📌 **操作建议**：采 RoboCasa 时**只取 `fixtures/`**（自建 MJCF，许可干净且正是我们缺的铰接件），
> **不取 objects**（Objaverse 派生，逐对象许可不可知）。
> 这条恰好也满足判据 (c)：objects 是换皮，fixtures 才是新几何。

RoboCasa365 的新增部分论文说是 "high-quality 3D assets **sourced from artists**"（57 个新类），
厨房布局来自「50 real-world homes with active listings on **Zillow.com**」的数字复刻。

---

### 2.5 RoboTwin 2.0 —— SAPIEN，对本管线**格式不通**

[LICENSE](https://raw.githubusercontent.com/RoboTwin-Platform/RoboTwin/main/LICENSE)：
MIT © 2025 Tianxing Chen（陈天行）。许可本身是七个里第二干净的。

**但格式锁死**。实查
[`envs/_base_task.py`](https://raw.githubusercontent.com/RoboTwin-Platform/RoboTwin/main/envs/_base_task.py) 首行：

```python
import sapien.core as sapien
from sapien.render import clear_cache as sapien_clear_cache
from sapien.utils.viewer import Viewer
```

**全仓库无 MuJoCo 路径。** 规模（[arXiv:2506.18088](https://arxiv.org/abs/2506.18088)）：
RoboTwin-OD **731 个实例 / 147 类**，50 个双臂任务，5 种本体。

> **裁决**：许可好、规模不小，但对一个 **MuJoCo-authoritative** 的管线，
> 它意味着**一整套 SAPIEN→MJCF 的转换工作**，而它的价值主张（双臂任务与轨迹）
> 恰恰是转换过程中最容易丢的那部分。**应当降到 P1，不进第一批。**
> 若要采，只采**几何**（判据 c 下它确实是新的：双臂场景里的工具类物件我们没有），放弃任务定义。

---

### 2.6 YCB —— 七个里唯一许可干净的资产来源

**一手许可，逐字**（官方数据站
[ycb-benchmarks.s3-website-us-east-1.amazonaws.com](http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/)）：

> **License for the data set: Creative Commons Attribution 4.0 International (CC BY 4.0)**
> **License for the code: MIT license**

（⚠️ `www.ycbbenchmarks.com` 主站当前返回 **HTTP 500**；上面这条取自它自己指向的官方 S3 数据站，
仍属一手。许可文本在 [Wayback 快照](http://web.archive.org/web/20260214231637/https://www.ycbbenchmarks.com/object-models/)
里的 models 页上**没有**出现 —— 那一页只给下载链接，**许可只在 S3 站上**。）

**血缘**：✅ **自己产出几何**，不是再打包。两套扫描系统：
UC Berkeley 的 BigBIRD 扫描台（5 RGBD + 5 高分 RGB，转台每 3° 一次共 120 个朝向）
与 **Google 扫描仪**。

**提供的格式**：
- Berkeley 台：Poisson 重建网格、体积距离场积分网格、两者的贴图版、点云、OpenRAVE Kinbody
- Google 扫描仪：**16k / 64k / 512k 面**三档网格 + 贴图版 + Kinbody

> ❌ **没有 MJCF，没有 URDF，没有碰撞网格。** 全部是视觉网格。
> → 对本管线：**必须跑 CoACD**，而这正好是本仓库已经有成熟参数与验收门槛的那条路径
> （`docs/02`、`docs/06`）。
>
> ⚠️ 官方原文另有一条对物理化很关键的提醒：
> "some objects, depending on their properties (e.g. **transparency**) may not have complete meshes."
> **透明物体的网格是残缺的** —— 这类资产进 CoACD 之前需要单独筛掉，否则会得到几何上无意义的凸块。

> **裁决：YCB 是七个里最应该第一个做的。** 许可干净可再分发 + 真实扫描几何（判据 c 满分）
> + 缺的恰好是我们已经会做的那一步（凸分解）。

---

### 2.7 PartNet / PartNet-Mobility —— 铰接几何的最佳来源，但**非商业**

这是**两个不同的数据集**，提案把它们并列是对的，但要分开裁。

**PartNet**（[官网](https://partnet.cs.stanford.edu/)）：
**573,585 个部件实例 / 26,671 个 3D 模型 / 24 类**，细粒度层次化部件标注。
派生自 **ShapeNet**，下载需注册为 ShapeNet 用户 → **受 ShapeNet 条款约束（非商业）**。
它是**部件分割标注**，不是仿真资产 —— 没有关节，没有 URDF。

**PartNet-Mobility**（SAPIEN，[CVPR 2020 论文](https://arxiv.org/pdf/2003.08515)，实测正文）：

| | 值（论文原文） |
|---|---|
| 模型 | **2,346** |
| 类别 | **46** 个常见室内类 |
| 可动部件 | **14,068** |
| 上游 | "All models are collected from **3D Warehouse** and organized as in ShapeNet" |
| 格式 | **URDF**，关节为**单根树状结构** |
| 碰撞 | ✅ **"For accurate simulation of contact, we decompose meshes into convex parts"** |

> ✅ **这是七个里唯一一个既有真铰接（关节+限位，URDF 编码）又已经做好凸分解的来源。**
> URDF → MJCF 在 MuJoCo 里是成熟路径（`mjcf` 可直接 compile URDF）。
> 判据 (b) 通过，判据 (c) 通过（铰接家具是我们完全缺的一类）。
>
> ❌ **卡在判据 (a)**：`sapien.ucsd.edu` 的 Terms of Use 明确限定**非商业研究与教育用途**，
> 且继承 ShapeNet 的非商业条款。
> ⚠️ **我没能直接抓到那份 ToU 的原文** —— `sapien.ucsd.edu` 在本机与 WebFetch 两条路径上
> 都超时/拒连（见 §6）。**上面这条按「未直接核实」处理，采用前必须由人打开该页确认。**

---

## 3. 提案里四个具体断言的核实

### 3.1 ✅ 「ManiSkill … 需要特别回溯 AI2-THOR、ReplicaCAD 等上游场景来源」—— **成立，而且还要加一个**

[ManiSkill3 官方场景数据集文档](https://maniskill.readthedocs.io/en/latest/user_guide/datasets/scenes.html)
列出的场景数据集是三个：

| 场景集 | 官方描述 |
|---|---|
| **RoboCasa** | "lots of procedurally generated scenes and fast to download" |
| **ReplicaCAD** | "small scene and fast to download" |
| **AI2THOR** | "lots of scenes and slow to download"（含 **ArchitecTHOR** 变体） |

> 提案说对了 AI2-THOR 和 ReplicaCAD，**漏了 RoboCasa**。
> 而 RoboCasa 是本次 Tier-1 的第 4 个来源 —— 即 **ManiSkill 的场景与我们 Tier-1 直接重叠**，
> 按判据 (c) 这部分是**换皮，不是新几何**。
>
> 另外 ManiSkill 自身的许可是**分裂**的：
> 代码 [Apache-2.0](https://raw.githubusercontent.com/haosulab/ManiSkill/main/LICENSE)，
> 而 README 声明**资产为 CC BY-NC 4.0**。**NC。**
> 官方文档还明说不提供上游许可信息，只说 "if you use these scenes in your work please cite
> ManiSkill3 in addition to the scene dataset authors" —— **许可要自己回溯到上游**，
> 这正是提案那句话的价值所在。

### 3.2 ✅ 「DexYCB … 物体几何回溯到 YCB」—— **成立，但许可是【降级】的，不要走这条路**

[DexYCB 官网](https://dex-ycb.github.io/) 声明数据集为 **CC BY-NC 4.0**，并提供
`models.tar.gz`（1.4G）。工具包
[dex-ycb-toolkit](https://raw.githubusercontent.com/NVlabs/dex-ycb-toolkit/master/README.md)
是 **GPL-3.0**。

> ⚠️ **决策含义比「回溯成立」更重要**：
> **YCB 本体是 CC BY 4.0（可商用），DexYCB 是 CC BY-NC 4.0（不可商用）。**
> 同一批几何，经过 DexYCB 就多了一层 NC。
> → **要 YCB 几何就直接去 YCB 拿**，不要因为 DexYCB 顺手就从那里取。
> 📌 这是一个「**上游更宽松**」的反直觉情形，值得单独记一笔。
>
> ⚫ 我**没有**逐文件比对 DexYCB 的 `models.tar.gz` 与 YCB 官方网格是否逐位一致，
> 只核实了两者的名义关系。见 §6。

### 3.3 ✅ 「RoboCasa 作为厨房和 household 场景扩展」—— **成立，固件确实是可复用资产**

见 §2.4。`fixtures/` + `fixture_registry/`（47 个 YAML）+ MJCF 是独立于场景文件的，
RoboCasa365 论文亦明文 "as MJCF objects"。**不是烘死在场景里的。**

### 3.4 ⚠️ 「DATA 层不提供可复用仿真几何」—— **基本成立，但有两个例外**

逐个查下来，DROID、BridgeData V2、Open X-Embodiment、AgiBot World、RH20T、
ALOHA/LeRobot、UMI/DexUMI、RoboTurk、GraspNet-1Billion 都是**轨迹 + 图像/点云**，
不含可直接复用的仿真网格。DROID 官网自述为 76k 轨迹 / 350h / 564 场景 / 86 任务，
数据内容是 `exterior_image_1_left` / `wrist_image_left` / `action`，**无 3D 重建产物**。

**两个例外**：
1. **DexYCB 附带 `models.tar.gz`** —— 但那是 YCB 的再打包（§3.2），不是新重建。
2. **DexGraspNet** 的物体几何来自 ShapeNet/其他上游，**仓库无 LICENSE 文件** ——
   既不是新重建，许可也不明。

> **裁决：提案这条成立。** 「除非有显式重建 + 许可」的限定是对的，
> 而实查下来**这个「除非」在本批 11 个 DATA 来源里一次都没触发**。

---

## 4. Tier 2 分级复核

### 4.1 P1

| 来源 | 是什么 | 许可（一手） | **应属层级** |
|---|---|---|---|
| **ManiSkill** | SAPIEN 上的 GPU 并行操作基准 | 代码 [Apache-2.0](https://raw.githubusercontent.com/haosulab/ManiSkill/main/LICENSE)，**资产 CC BY-NC 4.0** | **P1 保持**，但场景与 Tier-1 RoboCasa 重叠（§3.1）；NC + SAPIEN 双重障碍 |
| **RLBench** | CoppeliaSim 上的 100 任务基准 | ❌ **不是宽松许可** —— Imperial College 自定义协议：*"You may use the Software solely for **non-commercial, internal or academic research purposes**"*（[LICENSE](https://raw.githubusercontent.com/stepjam/RLBench/master/LICENSE)） | **降到 P2**：非商业 + CoppeliaSim（无 MJCF 路径） |
| **CALVIN** | 长程语言条件操作，PyBullet | [MIT](https://raw.githubusercontent.com/mees/calvin/main/LICENSE) | **降到 OVERLAY**：几何是少量桌面积木/抽屉台，无新增价值 |
| **VIMA-Bench** | 多模态提示基准，Ravens/PyBullet | [MIT](https://raw.githubusercontent.com/vimalabs/VimaBench/main/LICENSE) | **降到 OVERLAY**：程序化基元几何 |
| **BEHAVIOR-1K / OmniGibson** | 1000 个日常活动，Isaac Sim | 代码 [MIT](https://raw.githubusercontent.com/StanfordVL/BEHAVIOR-1K/main/OmniGibson/LICENSE)；**数据集需单独接受 ToS，且需接受 NVIDIA Isaac Sim EULA**（[setup.sh](https://raw.githubusercontent.com/StanfordVL/BEHAVIOR-1K/main/setup.sh) 有 `--accept-dataset-tos` / `--accept-nvidia-eula`） | **P1 保持但风险高**：USD/Isaac，无 MJCF 路径；双重 EULA。⚠️ 仓库已合并为 BEHAVIOR-1K 单体仓，`StanfordVL/OmniGibson` 已重定向 |
| **FurnitureBench / FurnitureSim** | 家具组装，Isaac Gym | [MIT](https://raw.githubusercontent.com/clvrai/furniture-bench/main/LICENSE) | **提到 P1 上位**：MIT + 真实可 3D 打印的家具零件几何（判据 a、c 都好），差 (b) |
| **Gymnasium-Robotics / D4RL** | Fetch/Shadow Hand 环境与离线 RL 数据 | [MIT](https://raw.githubusercontent.com/Farama-Foundation/Gymnasium-Robotics/main/LICENSE) / [Apache-2.0](https://raw.githubusercontent.com/Farama-Foundation/D4RL/master/LICENSE) | **降到 OVERLAY**：MuJoCo 原生但几何是基元，**零新几何** |
| **DexArt** | 铰接物体灵巧操作 | [Apache-2.0](https://raw.githubusercontent.com/Kami-code/dexart-release/main/LICENSE) | **P1 保持**：但其铰接几何来自 PartNet-Mobility → 与 Tier-1 #7 重叠，属换皮 |
| **Bi-DexHands** | 双灵巧手，Isaac Gym | [Apache-2.0](https://raw.githubusercontent.com/PKU-MARL/DexterousHands/main/LICENSE) | **降到 P2**：Isaac Gym，几何为基元 + 少量 YCB |
| **Google Scanned Objects** | 1030 件家用品实扫 | ✅ **CC BY 4.0**（[ICRA 2022 论文](https://ar5iv.labs.arxiv.org/html/2204.11918)） | ⭐ **提到 Tier 1**：见 §5 |

### 4.2 P2

| 来源 | 是什么 | 许可 | 应属层级 |
|---|---|---|---|
| **Meta-World** | 50 个 MuJoCo 操作任务 | [MIT](https://raw.githubusercontent.com/Farama-Foundation/Metaworld/master/LICENSE) | **OVERLAY**：MuJoCo 原生但几何全是基元 |
| **Ravens / CLIPort** | 桌面重排，PyBullet | [Apache-2.0](https://raw.githubusercontent.com/google-research/ravens/master/LICENSE) / [Apache-2.0](https://raw.githubusercontent.com/cliport/cliport/master/LICENSE) | **OVERLAY**：程序化基元 |
| **CausalWorld** | 因果结构操作，PyBullet | [MIT](https://raw.githubusercontent.com/rr-learning/CausalWorld/master/LICENSE) | **OVERLAY**：纯基元积木 |
| **HomeRobot** | 移动操作栈 | [MIT](https://raw.githubusercontent.com/facebookresearch/home-robot/main/LICENSE) | **P2 保持**：场景走 Habitat，几何非自有 |
| **Mobile ALOHA** | 真机双臂移动平台 | [MIT](https://raw.githubusercontent.com/MarkFzp/mobile-aloha/main/LICENSE) | **移到 DATA**：这是硬件 + 真机演示，不是仿真资产 |
| **Habitat 3.0** | 人机共居仿真 | [MIT](https://raw.githubusercontent.com/facebookresearch/habitat-lab/main/LICENSE) | **P2 保持**：ReplicaCAD/HSSD 场景另有许可；Habitat 格式，无 MJCF |
| **DexJoCo** | ⭐ **真项目**（[arXiv:2605.16257](https://arxiv.org/abs/2605.16257)，2026-05） | ✅ [MIT © 2026 Dexjoco contributors](https://raw.githubusercontent.com/brave-eai/dexjoco/main/LICENSE) | ⭐ **提到 P1**：**MuJoCo 原生** + MIT，11 个工具使用/双臂任务，1.1K 轨迹。见 §5 |
| **Panda-Gym** | Franka 基础任务，PyBullet | [MIT](https://raw.githubusercontent.com/qgallouedec/panda-gym/master/LICENSE) | **OVERLAY**：纯基元 |
| **NVlabs RoboLab** | ⭐ 真项目（[arXiv:2604.09860](https://arxiv.org/abs/2604.09860)），Isaac Lab 上 120 个新任务 | ⚫ 未查 | **P2 保持**：Isaac Lab / USD，与本管线格式不通 |
| **DuoBench / BiCoord** | ⭐ 均为真项目（[arXiv:2606.11901](https://arxiv.org/abs/2606.11901) / [arXiv:2604.05831](https://arxiv.org/abs/2604.05831)） | ⚫ 未查 | **P2 保持**。⚠️ **但 DuoBench 值得留意**：它自述任务配方带 **3D-printable assets** —— 可打印件意味着**有 CAD 源**，是罕见的「几何本身就干净」的情形 |

### 4.3 ❌ OVERLAY —— 提案说这层「不应新增几何」，**三个不成立**

| 来源 | 提案假设 | **实查** | 裁决 |
|---|---|---|---|
| **LIBERO-plus** | 无新几何 | ❌ **README 原文：「including hundreds of new objects, textures, and other required assets」**，资产树里有独立的 **`new_objects/`** 目录（与 `turbosquid_objects/`、`stable_hope_objects/` 并列） | ⭐ **移到 P1**。⚠️ 仓库**无 LICENSE 文件**；HF 数据集卡片声明 MIT。⚠️ 提案给的仓库路径不对，实为 [sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) |
| **MimicGen** | 无新几何 | ❌ 有 `mimicgen/models/robosuite/assets/{**objects**, **shapenet_core**, textures}` —— 8 个新对象 XML（咖啡机 base/body/lid/pod、drawer、drawer_long…）+ **`shapenet_core/mugs`** | **OVERLAY 保持**（增量很小），但**必须标注两条许可**：① [**NVIDIA License**](https://raw.githubusercontent.com/NVlabs/mimicgen/main/LICENSE) §3.3 *"The Work and any derivative works thereof only may be used or intended for use **non-commercially**"* ② `shapenet_core` 受 ShapeNet 非商业条款约束 |
| **SIMPLER** | 无新几何 | ❌ README 自述目录：`custom/: **custom object assets** (e.g., coke can, cabinet) and their infos`、`hab2_bench_assets/: **custom scene assets**`，甚至自带 `tools/**coacd_process_mesh.py**: tools for generating convex collision meshes through CoACD when adding new assets` | ⭐ **移到 P1**（real2sim 重建几何是真新几何）。[MIT](https://raw.githubusercontent.com/simpler-env/SimplerEnv/main/LICENSE)，但基于 **SAPIEN/ManiSkill2**，无 MJCF 路径 |
| **PerAct / PerAct2** | 无新几何 | 代码 Apache-2.0（[PerAct](https://raw.githubusercontent.com/peract/peract/main/LICENSE) / [PerAct2](https://raw.githubusercontent.com/markusgrotz/peract_bimanual/main/LICENSE)） | **OVERLAY 保持**，但⚠️**两者都建在 RLBench 之上** → **继承 RLBench 的非商业协议**（§4.1）。「Apache-2.0」这个标签会误导 |
| **OpenVLA-OFT LIBERO Eval** | 无新几何 | ✅ 确认：`experiments/robot/libero/` 只有 `run_libero_eval.py` / `libero_utils.py` / `regenerate_libero_dataset.py` 等脚本，**零资产** | **OVERLAY 确认**，[MIT](https://raw.githubusercontent.com/moojink/openvla-oft/main/LICENSE) |
| **RLinf LIBERO** | 无新几何 | ✅ 确认：仓库为纯训练框架（`rlinf/`、`examples/`、`toolkits/`），**无 assets 目录** | **OVERLAY 确认**，[Apache-2.0](https://raw.githubusercontent.com/RLinf/RLinf/main/LICENSE) |

### 4.4 DATA（真实轨迹，不是仿真资产）

| 来源 | 许可（一手） | 备注 |
|---|---|---|
| DROID | 仓库无 LICENSE 文件；HF 镜像 `KarlP/droid` 卡片声明 **cc-by-4.0** | 76k 轨迹 / 350h / 564 场景。**无 3D 重建** |
| BridgeData V2 | [MIT](https://raw.githubusercontent.com/rail-berkeley/bridge_data_v2/main/LICENSE) | |
| Open X-Embodiment | [Apache-2.0](https://raw.githubusercontent.com/google-deepmind/open_x_embodiment/main/LICENSE)（代码） | 聚合集，**逐子集许可各异**，必须逐个回溯 |
| AgiBot World | ⚠️ 仓库与 HF 卡片**均未声明** | |
| RH20T | ⚠️ 仓库无 LICENSE | |
| ALOHA / LeRobot | LeRobot 代码 Apache-2.0（[LICENSE](https://raw.githubusercontent.com/huggingface/lerobot/main/LICENSE) 版权行 "Copyright 2024 The Hugging Face team"） | |
| UMI / DexUMI | 均 MIT（[UMI](https://raw.githubusercontent.com/real-stanford/universal_manipulation_interface/main/LICENSE) / [DexUMI](https://raw.githubusercontent.com/real-stanford/DexUMI/main/LICENSE)） | |
| RoboTurk | ⚠️ 无独立仓库 LICENSE（robomimic 系） | |
| **DexYCB** | **CC BY-NC 4.0**（工具包 GPL-3.0） | 见 §3.2 —— **比 YCB 本体更严** |
| DexGraspNet | ⚠️ 仓库无 LICENSE | 物体几何来自 ShapeNet 系 |
| GraspNet-1Billion | [MIT](https://raw.githubusercontent.com/graspnet/graspnetAPI/master/LICENSE)（API） | 数据集本体许可另计 |

---

## 5. 与提案的分歧

按「证据强度 × 决策影响」排序。

| # | 提案 | 本文证据 | 建议 |
|---|---|---|---|
| **1** | LIBERO 列为可采一级来源 | 论文 checklist 明写资产许可 **[N/A]**；仓库含 **17 组 TurboSquid 商业模型** | **保留在 Tier 1 但标为「只用不发」** —— 可评测、可派生 CoACD 产物自用，**不得再分发网格** |
| **2** | robosuite 列为一级资产来源 | 全仓库仅 **16 个对象 XML**；碰撞为单 mesh 凸包 | **改列为「格式与运行时参照」，不是资产来源** |
| **3** | RoboCasa 资产按 CC BY 4.0 采纳 | 对象来自 Objaverse（**逐对象 NC/SA 共约 7.7 万件**）+ Luma.ai；README 的 CC BY 4.0 **覆盖不了上游** | **只采 `fixtures/`（自建 MJCF，许可干净且是我们缺的铰接件），不采 objects** |
| **4** | LIBERO-plus 属 OVERLAY（无新几何） | README 明写「**hundreds of new objects**」，资产树有 **`new_objects/`** | **移到 P1**；并注意仓库**无 LICENSE** |
| **5** | SIMPLER 属 OVERLAY（无新几何） | 自带 `custom/` 对象资产 + `hab2_bench_assets/` 场景资产 + **CoACD 工具** | **移到 P1** |
| **6** | RLBench 属 P1 | 许可是 **Imperial College 非商业/学术协议**，不是开源许可 | **降到 P2**；且 PerAct/PerAct2 **继承**该协议，其 Apache-2.0 标签有误导性 |
| **7** | MimicGen 属 OVERLAY | 增量确实小（8 个 XML + ShapeNet mugs），但许可是 **NVIDIA License 非商业** | **OVERLAY 保持**，但**许可标注必须改**为非商业 |
| **8** | Google Scanned Objects 属 P1 | **CC BY 4.0 + 1030 件真实扫描 + 已有社区 MuJoCo 转换**（`kevinzakka/mujoco_scanned_objects`） | ⭐ **提到 Tier 1**，与 YCB 同批做 —— 两者性质完全一样（实扫、CC BY、只有视觉网格、需 CoACD），**同一套工具链可以覆盖** |
| **9** | DexJoCo 疑为笔误 | **是真项目**：[arXiv:2605.16257](https://arxiv.org/abs/2605.16257)，[MIT](https://raw.githubusercontent.com/brave-eai/dexjoco/main/LICENSE)，**MuJoCo 原生** | ⭐ **P2 → P1**：全表里除 Tier-1 外**唯一同时满足 MIT + MuJoCo 原生**的来源 |
| **10** | ManiSkill 上游为 AI2-THOR、ReplicaCAD | 官方文档列的是 **RoboCasa + ReplicaCAD + AI2THOR** | 补上 RoboCasa；并注意 **ManiSkill 资产是 CC BY-NC 4.0** |
| **11** | FurnitureBench / Gymnasium-Robotics / Meta-World 等同列 P1/P2 | 前者 MIT + 真实家具几何；后两者 MuJoCo 原生但**几何全是基元** | FurnitureBench **P1 上位**；Gymnasium-Robotics / Meta-World / Panda-Gym / Ravens / CausalWorld / CALVIN / VIMA-Bench **全部降 OVERLAY**（零新几何） |
| **12** | Mobile ALOHA 属 P2 | 它是硬件平台 + 真机演示 | **移到 DATA** |
| **13** | 「RoboCasa365 是否独立发布」存疑 | **是真的，但不是独立仓库** —— 同一仓库 v1.0（2026-02-18），v0.2 才是原始 RoboCasa | 合并为一个条目，标注版本 |

### 5.1 由此得出的第一批建议（替代提案的七个）

| 优先级 | 来源 | 理由 |
|---|---|---|
| **1** | **YCB** | 唯一许可完全干净可再分发 + 真实扫描几何 + 缺的正是我们已成熟的 CoACD 那一步 |
| **2** | **Google Scanned Objects** | 与 YCB 同性质同工具链，CC BY 4.0，1030 件，规模是 YCB 的 13 倍 |
| **3** | **RoboCasa 的 `fixtures/` 子集** | 我们完全缺的铰接家具/家电，原生 MJCF，且是 RoboCasa 自建部分（许可可信） |
| **4** | **PartNet-Mobility** | 铰接几何最佳来源（14,068 可动部件，URDF + 已凸分解），**但须先确认非商业条款是否可接受** |
| 5 | LIBERO | 已在用；按「只用不发」处理 |
| 6 | DexJoCo | MuJoCo 原生 + MIT，规模小但零摩擦 |
| — | robosuite | 改为格式参照 |
| — | VLABench / RoboTwin 2.0 | **不进第一批**（前者无资产许可，后者 SAPIEN 锁死） |

### 5.2 📌 一条方法论建议：许可检查应当是**门禁**，不是检查

按 `CONTEXT.md` 的定义，**门禁 = 会拒绝的检查**；打印一个数字然后继续的，不算。

本次调研里有**四个**来源（VLABench、LIBERO-plus、AgiBot World、RH20T）
**根本没有可机读的许可声明**，还有两个（RoboCasa、DexYCB）的**声明与其上游冲突**。
如果资产入库流程只是「记录一下许可字段」，这六个会带着空字段或错误字段**静默进库**，
而问题要到分发时才暴露。

> **建议**：资产入库时加一个真正的门禁 ——
> **逐资产许可字段为空、或与其上游血缘声明冲突时，直接非零退出**，不产出条目。
> 📌 这与本仓库反复吃亏的那类错误同形：`docs/10 §2.3` 记的「一个靠样本量不足来通过的门，
> 等于没有门」，以及 CONTEXT.md 记的「渲染一致性测量印了一年数字却没有拦住任何东西」。

---

## 6. 未能核实

逐条写清**为什么**没核实，以及它有多要紧。

| # | 未核实项 | 原因 | 要紧程度 |
|---|---|---|---|
| 1 | **PartNet-Mobility / SAPIEN 的 Terms of Use 原文** | `sapien.ucsd.edu` 在本机 curl（60s 超时）与 WebFetch（ECONNREFUSED）**两条路径都不通**。§2.7 那条「非商业」来自搜索摘要转述，**不是一手** | ⚠️ **高** —— 它决定第 4 优先级来源能不能用。**采用前必须由人打开 `https://sapien.ucsd.edu/about` 亲自确认** |
| 2 | **ShapeNet Terms of Use 原文** | `shapenet.org/terms` 返回空响应 | ⚠️ 高 —— PartNet、MimicGen 的 `shapenet_core`、DexGraspNet 都依赖它 |
| 3 | **TurboSquid 对 LIBERO 那 17 组模型的具体授权** | LIBERO 侧完全无记录，TurboSquid 侧无法反查具体条目 | ⚠️ **高** —— 决定 LIBERO 派生物能否分发。⚫ 我只能说「未声明」，**不能断言「侵权」** |
| 4 | **RoboCasa / RoboCasa365 是否对 Objaverse 做过 CC-BY/CC0 过滤** | 论文与 README 均未提及；未逐对象检查元数据 | ⚠️ 高 —— 若做过，§2.4 的冲突就不存在。**这一条是可以被证伪的，值得优先去查** |
| 5 | **VLABench / RoboCasa 的碰撞几何形态** | VLABench 资产在 Google Drive（未下载）；RoboCasa 论文未述，未克隆仓库实查 | 中 —— 影响 CoACD 工作量估算，不影响是否采纳 |
| 6 | **`obj2mjcf` 默认是否走 CoACD** | 未读该工具源码 | 中 —— 关系到 VLABench 资产是否已凸分解 |
| 7 | **DexYCB `models.tar.gz` 是否与 YCB 官方网格逐位一致** | 未下载 1.4G 包比对 | 低 —— §3.2 的操作结论（直接去 YCB 拿）不依赖它 |
| 8 | **NVlabs RoboLab、DuoBench、BiCoord 的许可** | 时间所限，仅核实了「项目真实存在」 | 低 —— 三者均非 MuJoCo 路径，不影响第一批 |
| 9 | **YCB 主站的许可页** | `www.ycbbenchmarks.com` 全站 **HTTP 500**（本次调研期间） | 低 —— 许可原文已从其官方 S3 数据站取到（§2.6），仍属一手 |
| 10 | **RoboTwin-OD 的资产来源** | 论文与文档均未披露；`assets/_download.py` 指向外部下载 | 中 —— 但既已建议不进第一批，可延后 |
| 11 | **Open X-Embodiment 各子集的逐个许可** | 聚合了数十个来源，逐个回溯超出本次范围 | 中 —— 若日后要用其轨迹，必须逐子集查 |

> ⚫ **另一条边界**：本文所有「规模」数字都是**来源自述**，一个都没有实际下载清点。
> 按 `CONTEXT.md` 的习惯，这类数字应当标为上游声明值，不是实测值。
