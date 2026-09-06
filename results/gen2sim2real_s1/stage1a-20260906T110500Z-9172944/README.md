# Stage1 A — 资产导入与非生成正控（run_dir）

执行日期见 decision.md。三个样本：A01 cream_cheese、A04 porcelain_mug、A06 basic_popup_toaster。

## 可重复命令（在 repo 的 pipeline/appearance/ 下）

```bash
PY=<openvla-oft python>
INV=/home/sparkle1128/Desktop/notes/GEN2SIM2REAL_STAGE1_PLAN_2026-09-05/asset-inventory.json
RUN=/home/sparkle1128/embodied-sim-pipeline/results/gen2sim2real_s1/stage1a-20260906T110500Z-9172944

# 1) 导入：MJCF 编译 -> 米制 body-local canonical mesh + 物理快照 + 语义约束
$PY stage1a_asset_import.py   --inventory $INV --run-dir $RUN --assets A01,A04,A06
# 2) 相机清单（确定性，无 RNG；train 72 / dev 12 / test 32 @512px fovy45）
$PY stage1a_camera_plan.py    --provenance $RUN/canonical_asset/A01/provenance.json --out-dir $RUN
$PY stage1a_camera_plan.py    --provenance $RUN/canonical_asset/A04/provenance.json --out-dir $RUN
$PY stage1a_camera_plan.py    --provenance $RUN/canonical_asset/A06/provenance.json --out-dir $RUN
# 3) 条件渲染：orig / gref / coll (+ A06 proctruth)；RGB + camera-z 深度 + 精确分割掩码
$PY stage1a_conditioning.py   --run-dir $RUN --assets A01,A04,A06
# 4) 正负控 + gates 冻结（在看到任何生成结果之前）
$PY stage1a_controls.py       --run-dir $RUN --assets A01,A04,A06
# 5) 打包（本步）：source_inventory / archive_refs / 联系表 / manifests
$PY stage1a_package.py        --run-dir $RUN --inventory $INV
# 6) A_GS（GPU 机，appearance 环境）：
$PY stage1a_gs_r0.py          --run-dir $RUN --asset A01 --iters 2000
```

## 关键约定

- 相机：MuJoCo/OpenGL c2w（+X 右、+Y 上、-Z 视向），K 由 fovy=45° 推出；清单含
  逐相机 look-at 重投影断言（目标必须落在像主点，容差 0.5px）。
- 深度：**camera-z 米**，float16（打包时从 f32 压缩，全量最大量化误差
  1.12e-03 m），0 = 未命中（背景用精确分割清零）。
- 掩码：MuJoCo 分割缓冲的 geom id，非颜色阈值。
- gates.json 在任何生成输出存在之前冻结；阈值与负控证据见该文件 calibration 段。
