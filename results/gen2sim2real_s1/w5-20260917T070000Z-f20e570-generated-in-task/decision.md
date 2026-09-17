# W5 步骤 4/6/7 — 生成资产打包、换进任务、三臂闭环（libero_10 t0）

- 回合：`w5-20260917T070000Z-f20e570-generated-in-task`
- 计划条目：`GEN2SIM2REAL_落地计划_2026-09-14.md` W5 步骤 4（打包 + `asset_registry` 接入）、步骤 6（`MjSpec` 把 `tomato_sauce` 换成生成资产，必须走 `compiled_model_copy`）、步骤 7（三臂闭环 ≥30 局）。步骤 5（抓取扫描）在 physicalize 轮已跑：两罐都 0/18，对圆罐无判别力，不重复。W5b（打印）按 2026-09-17 指示跳过。
- 基线：main `f20e570`；box 工作区 `/root/x2/`，包 `/root/asset_packages/{G01,A08}`；脚本与 JSON 在本目录 `scripts/`、`data/`。
- 状态：**W5 步骤 4、6、7 完成**（2026-09-17）；G01/A08 包为 `candidate`，未上线；W5b 跳过。

## 0. 结论

1. **生成资产走完了从包到任务闭环的全程**：G01 打包（物理面 + 外观面 + 名义惯量，`load_package` 校验通过）、换进 libero_10 t0、四臂各 50 局。W5 的退出条件「三臂成功率与区间；生成资产全部关卡记录」达成；步骤 5 的抓取扫描沿用 physicalize 轮（两罐皆 0/18）。
2. **数字**：native 0.640、gsplat-原资产 0.620、native+G01 几何 0.540、gsplat-生成资产 0.540（各 50 局）。四臂两两都不显著（n=50 只能分辨 ≥0.27）。**方向**很干净：换渲染面 −0.02，换几何 −0.10，两者都换也是 −0.10——如果有代价，来自**物理面**（几何/碰撞），不来自泼溅。要把 −0.10 从噪声里分出来需要每臂 ≥200 局（约 1.5 h/臂 gsplat），是不是值得取决于 W8 要不要这个数。
3. **帧的绑定是这轮的实质工程**：G01 包的物体帧定义为 LIBERO 物体帧，`T_object_splat = T_bench_from_gen`（刚体配准 + 底面对齐），泼溅经同一矩阵进场景；场景换入不走 `MjSpec` 也不走 XML 往返，而是在 LIBERO 解析对象 XML 的那一行做进程级替换，三个环境（rollout、判官、取模型）同时换、`compiled_model_copy` 原样。
4. **两个包都是 `candidate`**：几何门 v4 没有对它们标定；惯量是名义值等 W5b 回写。没有上线到 `release`。

## 1. 步骤 4 · 两个包（G01 生成罐、A08 基准罐）

两件资产走**同一条**链，差别只在来源；A08 是为了让「gsplat-原资产」臂和「gsplat-生成资产」臂只差资产本身。

| | G01（生成） | A08（LIBERO tomato_sauce） |
|---|---|---|
| 物理面 canonical | `/root/w5_phys/generated/canonical.obj`（体素修复、水密、28.4 万面） | S3 canonical（LIBERO 网格 ×0.01）；惯量用 `/root/w5_phys/benchmark/canonical.obj`（修复、水密） |
| 凸包 | CoACD 1 个（`canonical-8232415299`） | CoACD 1 个（`canonical-b8f14ac86f`） |
| 质量 | **0.02663 kg 名义**（t0 场景里 `tomato_sauce_1_main` 的编译质量，`inertia_source: nominal`） | 同 |
| 惯量 | 水密 canonical 的转动惯量按名义质量缩放，再转到物体帧 | 同 |
| 外观面 | dense300 @8333 拟合，`x2_dense_fit_save.py`：**37.194 dB / floater 1.33%**（与记录 37.161 一致），149 976 点 | **42.180 dB / 1.49%**（基准贴图更平滑，更好拟） |
| `T_object_splat` | **`T_bench_from_gen`**（见 §2） | 单位阵 |
| 几何门 v4 | 未打分（门只在 A01/A04/A07 上标定） | 未打分 |

A08 走 S3 需要把它注册进 `stage1a_asset_import.KNOWN_IDS` 与 `SEMANTIC_CONSTRAINTS`（本轮改动，附测试结果 §5），inventory 用 LIBERO 自己的 MJCF/OBJ/贴图与 `mjcf_mesh_scale 0.01`，独立 run 目录 `/root/w5_appearance/run_a08`（避免覆盖 G01 的 `import_report.json`）。import 的身份诊断分支要 `trimesh`，`appearance` 环境原来没有——LIBERO 资产的 inventory 哈希与 canonical 天然不同（A01 也是 `canonical_matches_candidate_hash: false`），所以这条分支必走。

`asset_registry` 接入：包的 `provenance.canonical_geometry_hash` 取自各自 import_report（G01 `709ef94ce6c59557`…），与 W5 步骤 3 记录一致；没有新写 registry 条目（registry 的 ledger 语义在 W6 批量化时再接）。

## 2. 帧的决定（这轮最容易做错的一件事）

G01 的两张脸都在 TRELLIS 的帧里（罐轴 z、高 87.8 mm）；LIBERO 的 `tomato_sauce` 物体帧罐轴沿 y（extents 66.5 × 82.8 × 70.2 mm），`HopeBaseObject` 放置时再绕 x 转 90°，而 t0 的 50 个 init states 存的正是这个物体帧的位姿。所以：

- **G01 包的物体帧 = LIBERO tomato_sauce 帧。** 凸包与视觉 geom 以 `pos/quat` 带上 `T_bench_from_gen`，惯量张量旋转后写 `fullinertia`，`T_object_splat = T_bench_from_gen`——这正是包格式里那个字段存在的理由。canonical 文件本身不改帧（provenance 记 T）。
- **T 怎么来**：配准轮只存了尺度没存矩阵，重算刚体配准（`x2_register.py`，尺度固定 1，三个 seed 取 det>0 且代价最小者；一次 det=−1 的反射解被丢弃），ICP 中心对齐后再沿罐轴把**底面**对齐（+1.37 mm）——桌面接触与 `bottom_site` 才是 init states 编码的东西，中心对齐的更高的罐子会从桌面下 2.5 mm 处起步。
- 数：对齐后 extents 70.8 × 87.6 × 66.6 mm；面-面最近点 基准→生成 0.89 mm（p95 2.37）、生成→基准 1.13 mm（p95 2.27）；物体帧里凸包 y 范围 −41.7…46.3 对基准 −41.4…41.4（顶部高 4.9 mm）。指针 `data/T_bench_from_gen.json`。

## 3. 步骤 6 · 换进任务

计划写的是 `MjSpec`；实际插入点更靠前——**LIBERO 解析对象 XML 的那一行**（`hope_objects.py:15-27`，`HopeBaseObject.__init__` 按 `assets/stable_hope_objects/<obj>/<obj>.xml` 找文件）。`x2_swap.install({"tomato_sauce": <G01 的 LIBERO 风格 XML>})` 进程级替换，于是 MJWarp 的 rollout 环境、CPU 判官环境、取模型的临时环境**三个都**拿到同一个对象，场景仍由 robosuite 编译一次，`compiled_model_copy` 原样走，没有任何 XML 往返（`inertiagrouprange` 那个坑碰不到）。

G01 的 LIBERO 风格 XML（`asset_packages/G01/libero_object/tomato_sauce.xml`）：贴图视觉 mesh（group 1，contype 0）+ 1 个凸包 mesh（group 0，LIBERO 同款 solimp/solref/friction）+ 显式 `<inertial>` + 原封不动的三个 site。

场景检查（`data/scene_check.json`，CPU MuJoCo 从 init state 0 走 600 步）：

| | 基准 | 换入 G01 |
|---|---|---|
| `tomato_sauce_1_main` 质量 | 0.026633 kg | 0.02663 kg |
| 惯量对角 | 1.94 / 1.88 / 1.39 e-5 | 2.01 / 2.00 / 1.45 e-5 |
| geom | 25（1 视觉 + 24 盒） | 2（1 视觉 + 1 凸包） |
| init states | 50 × 123 | 逐位相同 |
| 落定位移 | −4.83 mm | −2.11 mm |
| 最深接触 | −0.14 µm | −0.08 µm |

闭环进程里判官环境的打印：native 臂 `25 geoms`、换入臂 `2 geoms`（`[x2] judge env` 行），证明判官也换了。

## 4. 步骤 7 · 四臂闭环

三臂按计划，加一臂把物理面与渲染面的效应拆开：

| 臂 | 场景几何 | 策略看到的罐子 | 资产包 |
|---|---|---|---|
| native | LIBERO 原件 | MJWarp 光栅（原贴图网格） | — |
| native_gen | **G01 换入** | MJWarp 光栅（G01 贴图网格） | G01（仅几何） |
| gsplat_a08 | LIBERO 原件 | A08 泼溅 | A08 |
| gsplat_g01 | **G01 换入** | G01 泼溅（经 `T_object_splat`） | G01 |

t0「put both the alphabet soup and the tomato sauce in the basket」，352 步（该任务演示 p90 向上取到 8 的倍数，W4 表），50 局 = 50 个 init bank 条目各一次，同一 checkpoint、同一判官。烟测各臂 1 局：两臂都跑通，G01 泼溅服务 353/353 帧身份校验、`distinct_artifact_sha256` 单值 `1bce6397…`，ONSETS 0；合成帧目检泼溅落在罐子上（`check/09_generated_in_task/`）。

### 4.1 结果（50 局/臂，cpu 判据 = warp 判据，逐局一致）

| 臂 | 成功 | Wilson 95% | vs native | z / p | 逐局一致 | 翻转局 |
|---|---|---|---|---|---|---|
| native | **32/50 = 0.640** | [0.501, 0.759] | — | — | — | — |
| gsplat_a08 | **31/50 = 0.620** | [0.482, 0.741] | −0.020 | −0.21 / 0.836 | 45/50 | 1, 4, 15, 20, 24 |
| native_gen | **27/50 = 0.540** | [0.404, 0.670] | −0.100 | −1.02 / 0.309 | 45/50 | 1, 6, 17, 39, 47 |
| gsplat_g01 | **27/50 = 0.540** | [0.404, 0.670] | −0.100 | −1.02 / 0.309 | 41/50 | 1, 2, 4, 6, 13, 15, 24, 39, 47 |

n=50 在 p≈0.6 处以 80% 功效只能分辨 ≥0.27 的差；四臂之间没有一对达到显著。指针 `data/x2_analysis.json`、`data/run_<arm>.json`（逐局判据、settle 指纹，去掉了逐步轨迹）。

读法（按效应拆）：
- **换渲染面，几何不动**（gsplat_a08）：−0.02，翻转 5 局且双向——与 W4 在 t7 上测到的 −0.04 同量级，仍是「未测到退化」。
- **换几何，渲染面不动**（native_gen）：−0.10。翻转 5 局全是 native 成 / gen 败（1, 6, 17, 39, 47）——方向一致但 n 不够。
- **两者都换**（gsplat_g01）：也是 −0.10，成功数与 native_gen 相同，翻转局是两者的并集（9 局）。泼溅没有在几何之上再扣分。
- 生成罐比基准高 4.9 mm、直径 x 向宽 3 mm、碰撞面是 1 个凸包而不是 24 个薄盒——策略从未见过这个物体，−0.10 是这些差别的总和，本轮分不开。

### 4.2 成本与身份

| | native | native_gen | gsplat_a08 | gsplat_g01 |
|---|---|---|---|---|
| 墙钟 | 2107.9 s | 2619.6 s | 2683.0 s | 3102.5 s |
| `chunk_step` | 1354.1 | 1387.3 | 1994.3 | 2020.4 |
| gsplat 服务往返 | — | — | 500.8 | 497.9 |
| 合成 | — | — | 118.9 | 112.3 |
| 泼溅渲染次数 | — | — | 35 300 | 35 300 |
| 身份校验 | — | — | 17 650 帧，单一 sha `ecd93ab5…` | 17 650 帧，单一 sha `1bce6397…` |

native_gen 比 native 慢 24% 而没有泼溅——凸包 mesh 碰撞比盒子贵，还是 G01 视觉 mesh（65 万顶点）拖了 MJWarp 的光栅，本轮没拆。ONSETS 四臂皆 0。

settle 后 qpos 指纹四臂两两都不同（0/50 相同）：几何不同的臂理应不同，gsplat_a08 与 native 几何相同却也不同——这是 W4g 记过的跨进程 settle 非确定性（当时 L2 4.5e-4），本轮没有用 `settle_cache`，配对只到「同一 bank 条目」这一层。

### 4.3 看图（`check/09_generated_in_task/four_arms_sheet.png`）

第 0 局第 144 步：两条原几何臂的机械臂正去抓 alphabet soup；两条 G01 几何臂的机械臂已撞到前排的奶盒与果汁——同一 bank 条目、同一策略，罐子换了几何以后整段轨迹就分岔了。第 0 局四臂都失败，所以这不是「谁对谁错」，只是「不再是同一局」的直观证据。

## 5. 测试与改动

- 仓库改动：`pipeline/appearance/stage1a_asset_import.py` 加 `A08` 到 `KNOWN_IDS`（不进 `ACTIVE_IDS`，与 G01 同理）与 `SEMANTIC_CONSTRAINTS`。外观测试套件（box `rlinf-train` 环境，`pytest -q`）：**284 passed, 2 skipped**。
- 新脚本全在本目录 `scripts/`（未入 `pipeline/`，仍是回合级工具）：`x2_register.py`、`x2_dense_fit_save.py`、`x2_build_g01.py`、`x2_build_a08.py`、`x2_swap.py`、`x2_scene_check.py`、`x2_patch_closed_loop.py`（由 W3 的 `w3_closed_loop.py` 派生出 `x2_closed_loop.py`，只加 `--swap-object` 与判官打印）、`x2_run_arm.sh`、`x2_analyze.py`、`x2_a08_s3.sh`。

## 6. 没做的 / 要说清的

- W5b（打印）跳过；质量惯量是名义值。等打印件上秤后回写 `inertia_source: measured`，重跑这四臂就是「名义 vs 实测」实验。
- G01 的碰撞面是 1 个凸包（CoACD 对近凸罐体只给 1 个），基准是 24 个薄盒——碰撞保真度的差别是「生成资产」身份的一部分，不是 bug；抓取判据对两者都无判别力（physicalize 轮）。
- 几何门 v4 未对 G01/A08 打分。
- A08 的物理面在步骤 7 没用上（场景保留 LIBERO 的盒子），只用了外观面。

## 7. 坑

- `run_w4.sh` 风格的启动脚本把 python 输出接到 `grep | tail -80`：**进程结束前日志一行都不出**，看进度只能数 `--save-frames` 落盘的帧或看 done 标记。
- `stage1a_asset_import` 的身份诊断分支 `import trimesh`，`appearance` 环境里没有；G01 那次没踩到是因为 G01 的哈希恰好匹配。LIBERO 资产必进这一支。
- `appearance` 环境没有 pytest；外观测试在 `rlinf-train` 里跑。
- 场景检查脚本里 `OffScreenRenderEnv` 用 EGL 起不来（`Cannot initialize a EGL device display`），闭环是 `MUJOCO_GL=osmesa`；判官换入与否改在闭环进程里打印确认。
- 生成的罐比基准高 4.9 mm：中心对齐会让它从桌面下起步。底面对齐是这轮的选择，记在 `T_bench_from_gen.json` 的 `bottom_shift_along_y_mm`。
- `mesh_other` 三个 seed 里有一个给出反射解（det = −1），必须筛。
