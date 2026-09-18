# 预筛门标定：凸包→网格间隙（hull gap）

代理量：凸包表面点到网格表面的距离 / 包围盒对角线，方向 hull→mesh，n=20000、seed=0。85 件计算成功，失败 ['076_timer']。

## 1 hull_gap_p95 排序（标 * 为撞顶或阶梯耗尽）

| # | id | hull_gap_p95 | hull_gap_p50 | 症状 |
|---:|---|---:|---:|---|
| 1 | 024_bowl | 0.1830 | 0.0051 | COACD_NA:thin_wall |
| 2 | 035_power_drill | 0.1480 | 0.0335 | SANITY:c2v_interior |
| 3 | 028_skillet_lid | 0.1458 | 0.0544 | GATE_FAIL:mass |
| 4 | 050_medium_clamp * | 0.1449 | 0.0245 | SANITY:part_cap_hit |
| 5 | 052_extra_large_clamp | 0.1446 | 0.0176 | COACD_NA:other |
| 6 | 051_large_clamp * | 0.1323 | 0.0178 | COACD_FAIL:ladder_exhausted |
| 7 | 011_banana | 0.1203 | 0.0035 | SANITY:c2v_interior |
| 8 | 065-j_cups * | 0.1203 | 0.0199 | SANITY:part_cap_hit |
| 9 | 027-a_skillet | 0.1197 | 0.0188 | COACD_NA:thin_wall |
| 10 | 065-h_cups * | 0.1151 | 0.0178 | SANITY:part_cap_hit |
| 11 | 073-g_lego_duplo | 0.1141 | 0.0239 | COACD_NA:thin_wall |
| 12 | 065-i_cups | 0.1131 | 0.0200 | ERROR:gate_failures |
| 13 | 037-b_scissors | 0.1107 | 0.0269 | PASS_CLEAN |
| 14 | 065-g_cups * | 0.1096 | 0.0180 | SANITY:part_cap_hit |
| 15 | 072-a_toy_airplane * | 0.1078 | 0.0429 | SANITY:part_cap_hit |
| 16 | 065-f_cups * | 0.1048 | 0.0177 | COACD_FAIL:ladder_exhausted |
| 17 | 065-e_cups * | 0.1003 | 0.0168 | COACD_FAIL:ladder_exhausted |
| 18 | 072-b_toy_airplane | 0.0999 | 0.0143 | SANITY:c2v_interior |
| 19 | 048_hammer | 0.0975 | 0.0237 | SANITY:bbox_inflation_abs |
| 20 | 025_mug | 0.0963 | 0.0144 | COACD_NA:thin_wall |
| 21 | 065-d_cups | 0.0947 | 0.0174 | ERROR:gate_failures |
| 22 | 065-c_cups | 0.0940 | 0.0164 | GATE_FAIL:watertight |
| 23 | 038_padlock | 0.0922 | 0.0093 | SANITY:c2v_interior |
| 24 | 027_skillet | 0.0882 | 0.0140 | COACD_NA:thin_wall |
| 25 | 065-b_cups * | 0.0869 | 0.0174 | SANITY:part_cap_hit |
| 26 | 072-c_toy_airplane * | 0.0842 | 0.0078 | COACD_FAIL:ladder_exhausted |
| 27 | 065-a_cups | 0.0805 | 0.0189 | ERROR:gate_failures |
| 28 | 033_spatula | 0.0759 | 0.0234 | COACD_NA:thin_wall |
| 29 | 022_windex_bottle | 0.0724 | 0.0175 | SANITY:c2v_interior |
| 30 | 063-a_marbles * | 0.0706 | 0.0207 | COACD_FAIL:ladder_exhausted |
| 31 | 073-e_lego_duplo * | 0.0705 | 0.0012 | COACD_FAIL:ladder_exhausted |
| 32 | 059_chain * | 0.0667 | 0.0215 | SANITY:part_cap_hit |
| 33 | 029_plate | 0.0650 | 0.0126 | COACD_NA:thin_wall |
| 34 | 031_spoon | 0.0641 | 0.0189 | COACD_NA:other |
| 35 | 037-a_scissors | 0.0632 | 0.0142 | PASS_CLEAN |
| 36 | 037_scissors | 0.0632 | 0.0142 | PASS_CLEAN |
| 37 | 072-e_toy_airplane | 0.0609 | 0.0036 | ERROR:gate_failures |
| 38 | 042_adjustable_wrench | 0.0605 | 0.0161 | COACD_NA:other |
| 39 | 072-d_toy_airplane | 0.0596 | 0.0045 | PASS_CLEAN |
| 40 | 070-a_colored_wood_blocks * | 0.0541 | 0.0074 | SANITY:part_cap_hit |
| 41 | 073-c_lego_duplo * | 0.0501 | 0.0039 | COACD_FAIL:ladder_exhausted |
| 42 | 073-a_lego_duplo * | 0.0496 | 0.0020 | COACD_FAIL:ladder_exhausted |
| 43 | 073-b_lego_duplo * | 0.0481 | 0.0033 | COACD_FAIL:ladder_exhausted |
| 44 | 073-f_lego_duplo | 0.0460 | 0.0023 | ERROR:gate_failures |
| 45 | 019_pitcher_base | 0.0458 | 0.0044 | SANITY:c2v_interior |
| 46 | 071_nine_hole_peg_test | 0.0407 | 0.0003 | SANITY:c2v_interior |
| 47 | 073-d_lego_duplo | 0.0384 | 0.0022 | GATE_FAIL:watertight |
| 48 | 043_phillips_screwdriver | 0.0382 | 0.0087 | SANITY:c2v_interior |
| 49 | 044_flat_screwdriver | 0.0379 | 0.0087 | PASS_CLEAN |
| 50 | 005_tomato_soup_can * | 0.0369 | 0.0039 | SANITY:part_cap_hit |
| 51 | 030_fork | 0.0340 | 0.0082 | PASS_CLEAN |
| 52 | 007_tuna_fish_can | 0.0329 | 0.0055 | SANITY:c2v_interior |
| 53 | 010_potted_meat_can | 0.0308 | 0.0137 | SANITY:c2v_interior |
| 54 | 032_knife | 0.0267 | 0.0057 | COACD_NA:other |
| 55 | 006_mustard_bottle | 0.0253 | 0.0066 | SANITY:c2v_interior |
| 56 | 003_cracker_box | 0.0202 | 0.0019 | SANITY:c2v_interior |
| 57 | 016_pear | 0.0193 | 0.0001 | PASS_CLEAN |
| 58 | 002_master_chef_can | 0.0174 | 0.0057 | SANITY:c2v_interior |
| 59 | 021_bleach_cleanser | 0.0166 | 0.0039 | SANITY:c2v_interior |
| 60 | 026_sponge | 0.0135 | 0.0041 | PASS_CLEAN |
| 61 | 040_large_marker | 0.0129 | 0.0048 | PASS_CLEAN |
| 62 | 013_apple | 0.0126 | 0.0001 | SANITY:c2v_interior |
| 63 | 012_strawberry | 0.0094 | 0.0019 | SANITY:c2v_interior |
| 64 | 062_dice | 0.0078 | 0.0028 | GATE_FAIL:scale |
| 65 | 004_sugar_box | 0.0077 | 0.0013 | SANITY:c2v_interior |
| 66 | 061_foam_brick | 0.0074 | 0.0039 | SANITY:c2v_interior |
| 67 | 071-c_nine_hole_peg_test | 0.0070 | 0.0026 | PASS_CLEAN |
| 68 | 071-b_nine_hole_peg_test | 0.0070 | 0.0003 | SANITY:c2v_interior |
| 69 | 009_gelatin_box | 0.0064 | 0.0014 | PASS_CLEAN |
| 70 | 077_rubiks_cube * | 0.0064 | 0.0023 | SANITY:part_cap_hit |
| 71 | 018_plum | 0.0063 | 0.0004 | SANITY:c2v_interior |
| 72 | 008_pudding_box | 0.0059 | 0.0010 | PASS_CLEAN |
| 73 | 015_peach | 0.0059 | 0.0000 | SANITY:c2v_interior |
| 74 | 014_lemon | 0.0046 | 0.0003 | PASS_CLEAN |
| 75 | 070-b_colored_wood_blocks | 0.0045 | 0.0025 | SANITY:c2v_interior |
| 76 | 063-b_marbles | 0.0032 | 0.0013 | PASS_CLEAN |
| 77 | 056_tennis_ball | 0.0029 | 0.0002 | PASS_CLEAN |
| 78 | 036_wood_block | 0.0029 | 0.0010 | PASS_CLEAN |
| 79 | 054_softball | 0.0029 | 0.0000 | PASS_CLEAN |
| 80 | 055_baseball | 0.0026 | 0.0000 | PASS_CLEAN |
| 81 | 053_mini_soccer_ball | 0.0026 | 0.0002 | PASS_CLEAN |
| 82 | 058_golf_ball | 0.0021 | 0.0006 | PASS_CLEAN |
| 83 | 057_racquetball | 0.0009 | 0.0000 | PASS_CLEAN |
| 84 | 017_orange | 0.0007 | 0.0000 | PASS_CLEAN |

## 2 阈值扫描（hull_gap_p95 ≥ t 判为复杂）

| t | 判为复杂 | 命中 | 漏判 | 误判 |
|---:|---:|---:|---:|---:|
| 0.01 | 62 | 18 | 1 | 44 |
| 0.02 | 56 | 18 | 1 | 38 |
| 0.03 | 53 | 18 | 1 | 35 |
| 0.04 | 46 | 17 | 2 | 29 |
| 0.05 | 41 | 15 | 4 | 26 |
| 0.06 | 38 | 13 | 6 | 25 |
| 0.07 | 31 | 12 | 7 | 19 |
| 0.08 | 27 | 10 | 9 | 17 |
| 0.09 | 23 | 8 | 11 | 15 |
| 0.10 | 17 | 8 | 11 | 9 |
| 0.11 | 13 | 4 | 15 | 9 |
| 0.12 | 8 | 3 | 16 | 5 |
| 0.13 | 6 | 2 | 17 | 4 |
| 0.14 | 5 | 1 | 18 | 4 |
| 0.15 | 1 | 0 | 19 | 1 |
| 0.16 | 1 | 0 | 19 | 1 |
| 0.17 | 1 | 0 | 19 | 1 |
| 0.18 | 1 | 0 | 19 | 1 |
| 0.19 | 0 | 0 | 19 | 0 |
| 0.20 | 0 | 0 | 19 | 0 |
| 0.21 | 0 | 0 | 19 | 0 |
| 0.22 | 0 | 0 | 19 | 0 |
| 0.23 | 0 | 0 | 19 | 0 |
| 0.24 | 0 | 0 | 19 | 0 |
| 0.25 | 0 | 0 | 19 | 0 |
| 0.26 | 0 | 0 | 19 | 0 |
| 0.27 | 0 | 0 | 19 | 0 |
| 0.28 | 0 | 0 | 19 | 0 |
| 0.29 | 0 | 0 | 19 | 0 |
| 0.30 | 0 | 0 | 19 | 0 |

## 3 三个候选量并列

正类 = 撞顶或阶梯耗尽的 19 件。

| 候选量 | 判定方向 | 最优工作点（判为复杂 ≤30） | 命中 | 漏判 | 误判 |
|---|---|---|---:|---:|---:|
| hull_gap_p95 | ≥ t 判为复杂 | t=0.08（判为复杂 27 件） | 10 | 9 | 17 |
| 壁厚比 thickness_ratio | < t 判为薄壁（取补集） | t=0.04（判为复杂 28 件） | 12 | 7 | 16 |
| 连通分量数 components | ≥ t 判为复杂 | t=20.00（判为复杂 27 件） | 10 | 9 | 17 |

## 4 参考点

- 撞顶/耗尽件（正类）的 hull_gap_p95 中位数：0.0842
- 其余件（负类）的 hull_gap_p95 中位数：0.0340
- `003_cracker_box` 的 hull_gap_p95：0.0202
- 10 只杯子的 hull_gap_p95 中位数：0.1048

