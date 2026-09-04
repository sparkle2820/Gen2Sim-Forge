# preflight — 诊断探针

一次性但值得留存的探针。每一个都对应调查里的一次「先复现，再归因」，留下来是因为
**重跑一次比重写一次便宜**，而且它们各自钉着一条容易复发的错误。

上一层：[`../README.md`](../README.md) ·
调查记录：`docs/17-MJWarp任务归零调查.md`、`docs/18-四套成绩与求解器保真度.md`（docs 分支）

| 探针 | 回答什么 | 它防住的错误 |
|---|---|---|
| [`closed_loop_video.py`](closed_loop_video.py) | 真实策略闭环跑失败任务，存视频 + 逐步谓词 gap | 此前所有探针都是**开环**的，系统性地看不到只在闭环抓取时发作的失败 |
| [`obs_freshness.py`](obs_freshness.py) | robosuite 的 `_get_observations()` 是不是缓存 | 写完 qpos 读回来是陈值，不报错、不返回 None。见 [`../../env/test_cpu_observations_are_not_stale.py`](../../env/test_cpu_observations_are_not_stale.py) |
| [`proprio_ab.py`](proprio_ab.py) | 评测喂的本体感受与训练语料是不是同一个量 | 写入必须断言生效，读取必须绕开观测缓存 |
| [`verify_sweep.py`](verify_sweep.py) | 两个 worker 的有序扫描是否真的互不相交 | **按初始状态指纹判，不按游标判**——读游标和 grep 源码都能通过而运行时仍重叠 |

## 为什么少了三个

`jitter_probe.py`、`swap_render_probe.py`、`render_ab.py` 把
`turbovla_step_2200.pth` 写死，主线换回 OpenVLA-OFT 后它们跑不起来，已移到
[`../../legacy/turbovla/probes/`](../../legacy/turbovla/probes/)。**它们的结论仍
然有效并被主线引用**（抖动→`env/mjwarp_newton_pivot_floor.py`；陈旧观测→上表
`obs_freshness` 那一行的测试；render MAE 与成功数 r=+0.923）；改成
OpenVLA-OFT 只需换 `build_from_cfg` 那一处。

`preflight` 意味着「跑之前先过一遍」——把跑不起来的探针留在这里，这个名字就是假的。

## 加新探针时

`PROBE_POLICY` / `--policy` 之类的开关要收下策略名，不要写死 checkpoint 路径；
凡是「写进去再读出来」的检查，**必须断言读到的值随写入而变**，否则读到缓存也会
显示成一个看着合理的数字。
