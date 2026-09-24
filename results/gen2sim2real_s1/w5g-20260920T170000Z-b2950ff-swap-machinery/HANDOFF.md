# 交接：w5g 之后的盒子状态与下一步

写给接手的人（可能是横向同事，也可能是明天的自己）。

## ⚠ 2026-09-24 更新：生成件的摆放修了，旧的全量件结论要重读

`decision.md` §52–§55。要点：

1. **`align_axes` 有实错**：D2a 子集 6 件里 plate 倒扣、white_yellow_mug 侧躺、
   moka_pot 与 tomato_sauce 偏航 180°。**C6/C7/D3a/D4c 的生成件全带着这些错。**
   新代码 `libero_visual.replace_object_visual()`：上轴按生成器约定（Hunyuan3D 2.1 是 +y），
   偏航与包围盒内平移对原件配准，多部件整件只写一次。旧函数保留只为复现旧条件。
2. **D3r（同 6 件全量、新摆放）= 24/30**，q̂ 0.331 → 0.162，与「仅碰撞体」的 D2a 不可分辨。
   §49「全量件每件贵四倍、不能投产」撤回。
3. **两只杯子的生成件没有把手**：M1 只喂了 `az035` 一张输入图，把手被杯身挡住。
   改用 `az125` 重新生成后把手就有了（`/root/m1_az125_painted/`）。D3h 检验它值多少。
4. **GPU1 现在被 Robbyant 挑战赛的评测占着**（2026-09-24 15:16 起）。本线评测改用 GPU0，
   D3h 的逐集确定性核对同时充当换卡核对。
5. **D3h = 27/30**，q̂ = 0.081，与 D2a（仅碰撞体）同一个数；T10 0 → 3/3，抽帧证实策略重新捏杯把（§56）。
6. **⚠ 贴图管线的错（§58）**：`mesh_to_msh_arrays` 写 msh 时 V 没翻、UV 接缝被焊死，
   **C6/D3a/D3r/D3h 的生成贴图在 MuJoCo 里都是乱的**（D3r/D3h 已渲染证实，其余同代码推断）。
   已修：`uv_fix=True` 为 `replace_object_visual` 默认；复现 D3r/D3h 用 `build_d3r.py --legacy-uv`。
7. **Seed3D 已开通会员可直接用**（到限额再报）。D2a 子集 6 件已生成（14.4 元），
   100 万面须先用 pymeshlab 保 UV 抽稀（`seed3d_decimate.py`；pymeshlab 在 `/root/pylibs_pml`，`--target` 安装）。
8. **2026-09-24 收工时 D3t → D3s 仍在跑**（`/root/d3ts_chain.sh`，GPU0，约 95 min）。
   D3t = D3h 只修贴图；D3s = Seed3D，参照 D3t；预先登记在 §59。
   **明天先读结果**：`/root/d3t_chain.log`、`/root/d3s_chain.log` 末尾是判读输出；
   链结束会自动还原资产，用 `count_prims.py` 核 18/18。然后写 §60 判读。

### 盒子清理（2026-09-24，用户逐项拍板）

LingBot-VA、TurboVLA 安装与训练产物、HF 数据集缓存的重复副本、两份 MJWarp/MuJoCo 混域数据集、
重复的 Hunyuan 上色权重、openvla-7b 基座与 7 月 spatial 微调：共约 484 GB，清单在 `/root/removed_manifests/`。
**保留**：`/root/turbovla_assets/weights/openvla-7b-oft-finetuned-*`（本线评测用 libero-10 那份）、
`mjwarp_domain_dataset_official`（单域，不满足删除条件）、LIBERO 原始 hdf5、HF `physical-intelligence/libero`。

### 今天新踩的两个坑

- **`pgrep -f 模式` 会匹配到 ssh 远端命令行自己**：`ssh lxc 'pgrep -f "[d]3h_chain" || 启动…'`
  里整条命令都含 `d3h_chain` 字样，pgrep 命中自己，于是「已在跑」、没启动。
  判断要用 `ps -eo args | grep "^bash /root/xxx.sh"` 这种锚定行首的写法。
- **评测崩了判读脚本仍会写矩阵**：D3h 第一次 OOM 0 集，旧判读把空列表写进了
  `paired_matrix.json`。新判读（`d3h_verdict.py`）不足 30 集直接退出；旧的 `d3a/d4c/d3r_verdict.py`
  仍是旧写法，复用前先改。

## 盒子当前状态（2026-09-21 04:5x UTC）

- **LIBERO 资产：原始状态。** 62 个文件逐字节核验 0 不一致，`collision_coacd/` 残留 0。
  备份在 `/root/libero_asset_backup`（277 MB，2026-09-20 建，与发布态一致）。
- **无后台进程**，GPU0 363 MiB / GPU1 1439 MiB，均 0 % 占用。
- `~/.libero/config.yaml` 的 `init_states` 指向 LIBERO 原始目录。
  重落定产物在 `/root/init_resettled_{orig,coacd,std42,proto}/`，**未被启用**。

## 要复现本轮结论，跑什么

全部脚本在本目录 `scripts/`，也在 box 的 `/root/` 下。

| 想复现 | 命令 |
|---|---|
| msh 格式判读 | `python test_msh_roundtrip.py`（88 个文件逐字节往返） |
| 碰撞体改写 | `OMP_NUM_THREADS=8 python libero_collision.py --objects all --threshold 0.05` |
| 质量钉回 | `python preserve_mass.py` |
| 落定门禁逐件 | `python run_settle_gate.py` → `settle_gate_report.json` |
| 阈值标定 | `python recalibrate_gate.py` |
| 分流决策自检 | `python route_with_settle.py` |
| 生成器输入图 | `python render_inputs_v2.py --outdir /root/gen_inputs_v3` |
| 单件生成资产替换 | `python swap_generated.py` 然后 `bash finish_swap.sh` |
| 回滚 | `python libero_swap.py restore`（0.3 s；怀疑不一致时加 `--full`） |

⚠ **改资产前必须确认没有 eval 在跑**。本轮因为在 eval 运行中改了它正在读的 XML，
作废了一整轮 C1。

## 下一步：M1.2 批量生产（未开始）

- 18 件 × 3 实例 × 2 seed × 2 贴图 = 216 件，按实测 3.1 min/件 约 **11 小时单卡**
- 输入图已就绪：`/root/gen_inputs_v3/`（含 `manifest.json`）
- **盒子共享，长跑前须发占用公告**——这是本线在 x4 轮欠过一次的账
- 台账要记：每件每阶段耗时、拒收原因、门禁数值、加载与落定、换进任务能否跑通

## ⚠ 给横向：30 集评测协议的检出下限是 20 pp（2026-09-22 测定）

**若你那边也在用 `libero_10` + `--num_trials_per_task 3`（= 30 集）
并报告小于 20 pp 的效应，那个数字很可能测不出来。**

原因与修法都在 `decision.md` §33，要点：

1. **各条件是配对的**。该协议用冻结 init_states、固定 task order `[0..9]`，
   第 k 集在所有条件下是同一个初始状态。所以不该用独立二项标准误，
   而该用 McNemar——不确定性只由**翻转的集数**决定。
2. **逐集结果不用重跑就能拿到**：日志里
   `Saved rollout MP4 ... episode=N--success=True/False--task=...`
   每行就是一集。解析脚本 `scripts/paired_analysis.py` 直接可用。
3. **检出下限**：30 集下需 **≥6 集单向翻转（20.0 pp）** 才能 p<0.05。
   有双向翻转时门槛更高。

我因此撤回了自己两条结论：「贴图退化值 6.7 pp」（实测只翻 4 集，p=0.625，
方向都不确定）和「选择性平面化挽回 10 pp」（只翻 7 集，p=0.453，
逐任务看是任务间洗牌不是整体改善）。**在此之前我已据此做了三次白费的迭代。**

要把 10 pp 级别的效应测出来需 **105 集/条件 × 2 条件 ≈ 2.6 小时**机时
（`scripts/power.py` 可算任意效应的所需样本）。

**建议**：任何要当结论报的协议，在**第一次评测之前**就算清楚它能分辨多大的效应。

## 工厂口径汇总（2026-09-22）

`decision.md` §35 与 `figs/fig_factory_scorecard.png`：
件/小时 11.1（k=3 择优、N=18、单卡）；元/件 的本地-云端盈亏平衡在
27–49 元/GPU·小时（自有 3090 电费约 0.21 元/小时，低两个数量级）；
失败率分三层，只有第三层（策略成功率）是交付意义上的成本。
**产能与成本都不是瓶颈，瓶颈在碰撞体保真度。**

## ⚠ 给横向：碰撞体参数这条路已经走到头，别重复试（2026-09-22）

**五种干预全部与「直接跑 CoACD standard」不可分辨**（同一组冻结 30 集、配对 McNemar）：

| 干预 | 结果 |
|---|---|
| C9 全 OBB（每个凸包换成其 OBB，457 块） | p = 1.000 |
| C10 选择性平面化（hull/obb 体积比 > 0.85 的换 OBB） | p = 0.453 |
| C11 逐件把 `max_convex_hull` 设成原件基元数 | p = 1.000 |
| 顶点投影到拟合平面（`facet_snap.py`） | 评测前判死：共享顶点被拉扯，**法向数反升** |
| 半空间重建 ×2（`halfspace_rebuild.py`） | 评测前判死：体积变化中位 4.10 % / 47.66 % |

**单件损伤概率 q ≈ 0.105**（仅换碰撞体），五种干预后区间全部重叠。
**要继续降得换根本不同的方法**（沿功能面分解、或把碰撞体学出来），
不是接着调 threshold / cap / merge。

### 两个可以直接拿去用的判据

1. **内部净空**（`scripts/clearance2.py`）：在从顶部**可达**的高度上，
   沿 16 个方位角求各层内切半径，取最大层。
   ⚠️ 必须带可达性——不带的话密封空壳（如 `alphabet_soup`）会被判出 39 mm 假内腔。
   实测 `basket` 原件 64.6 mm；CoACD cap=5 掉到 47.5 mm、cap=10 回到 59.3、cap=20 到 60.8，
   **在 ~61 mm 处趋平，不会回到 64.6**。
2. **空腔门禁**（`scripts/c11_gate.py`）：中心竖线自顶向下，400 点，
   落在任一碰撞块内即算实体。在已知真值上验过：
   `basket` 87.8 %、`white_yellow_mug` 94.8 %、`moka_pot` 12.5 %（有盖）、
   `butter`/`black_book`/各瓶罐 0.2 %（实心）。

### 一个省机时的做法

这一轮有 **三次在评测前用代理指标判死**（C8 第一版 UV 乱贴、顶点投影、半空间重建两版），
累计省约 60 min 机时。前提是代理指标先被一次真评测验证过与成功率相关。

### 真正有用的那个数

**每替换一件资产，用到它的任务失败概率增加约 10 %（仅碰撞体）或 24 %（几何+贴图+碰撞全量）。**
可直接乘：换 k 件成功率 ≈ (1−q)^k。
**所以不必等碰撞体做到完美——每场景只换 1–2 件的规模现在就能投产。**
见 `decision.md` §40、`figs/fig_perobj_q.png`。

## 五个已知坑（都踩过，别再踩）

**坑 0（2026-09-22 新增，险些毁掉一次评测）：`import` 一个脚本就等于跑它。**
本仓库的 `preserve_mass.py`、`libero_collision.py` 等主逻辑写在模块顶层，
**没有 `if __name__ == "__main__"` 保护**。
我只是想看 `preserve_mass` 导出哪些函数，写了
`importlib.import_module("preserve_mass")`——它**在评测进行中把整套质量修正又跑了一遍**。
这次侥幸：残差本来就是 0.000 %，它算完发现无需修正，**没有写任何 XML**
（实测 18 个 XML 的 mtime 全部停在评测启动之前）。
**若残差非零，它会在评测中途改写 XML，那一局直接作废**——与当初污染 C1 是同一机制。
要看模块接口用 `grep -nE "^def |^class "`，不要 import。

**坑 0b（2026-09-22 新增）：`wine_bottle_red_main.xml` 是孤儿，且引用一个不存在的贴图。**
`mj_load_check.py` 会报
`FAIL wine_bottle_red_main.xml  ValueError: Error opening file 'template.png'`。
**这是 LIBERO 资产自带的缺陷，不是替换造成的**——`template.png` 在
`/root/libero_asset_backup` 里**也不存在**。
该 XML 不被任何 bddl/场景引用（`turbosquid_objects.py:99` 只注册
`wine_bottle` → `wine_bottle.xml`），基线/C2/C6/C11 都在该缺陷下完成了 30/30。

我为 D3a 加的加载自检守卫因此**误杀了一次评测**（好在是在评测启动前）。
跑加载自检时要把这个孤儿排除：
`grep -E "^\s+(OK|FAIL)" | grep -v wine_bottle_red_main | grep -c FAIL`
（见 `scripts/relaunch_d3a.sh`）。

### 原有三条


1. `wsl.exe -- bash -c "... $VAR ..."` 里的 `$VAR` 会被本地 shell 先吃掉。写脚本文件，别内联。
   本轮踩了三次。
2. Git Bash 会把 `/home/...` 改写成 Windows 路径。用 `MSYS_NO_PATHCONV=1`。
3. `TaskStop` 只杀本地包装，**不杀远端进程**。本轮因此出现两个 CoACD 进程同时写同一批 XML。
   远端要 `pkill -9 -f <脚本名>` 并核验。

## 一个未解的问题

`butter` 只有 1 块凸包（黄油本身近似凸体），却在落定测试中原地摇晃约 40 °/s。
机制定位到「扫描网格的凸包底面并非严格平面 → MuJoCo mesh 接触形成摇摆极限环」，
但**没有验证过**：把底面强制压平能不能解决。这是 M1.2 期间值得花半小时试的。

## GPU 上的陈年残留（2026-09-21 发现，未处理）

`nvidia-smi --query-compute-apps` 显示 5 个 `w3_gs_service.py` 常驻进程，
来自 w3 / w4 / x2 几轮，最久已运行约 3 天，各占约 350 MiB：

```
440268  w3_gs_service.py --socket /tmp/scale_gs.sock --asset A01
533306  w3_gs_service.py --socket /tmp/w4full_gs_full_gsplat.sock --asset A01
549488  w3_gs_service.py --socket /tmp/x2_gs_smoke_gen.sock --asset G01
（另两个同类）
```

它们让 M1.2 第三片的 seed 耗时从 73 s 分化到 155 s。
**本线不擅自清理共享盒子上别人的进程**；若确认无用，由用户或横向同事决定是否 kill。
