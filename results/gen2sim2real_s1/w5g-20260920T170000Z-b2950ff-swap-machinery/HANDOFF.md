# 交接：w5g 之后的盒子状态与下一步

写给接手的人（可能是横向同事，也可能是明天的自己）。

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

## 三个已知坑（都踩过，别再踩）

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
