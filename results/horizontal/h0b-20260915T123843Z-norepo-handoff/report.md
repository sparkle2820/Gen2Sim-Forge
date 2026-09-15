# 回传 H0b 2026-09-15T12:38:43Z

总体状态: PARTIAL
证据目录: `<lxc>/horizontal_runs/h0b-20260915T123843Z`

## A 交接模式

### A1 执行方位置

- 中继机: Ubuntu 24.04.4 LTS，主机名 `<relay-host>`，工作目录 `<relay>`；数据分区 `/` 可用 30 GiB，inode 可用 30,211,373
- 到 LXC 的连接: SSH 别名 `zjui-lab`；`HostName=<lxc-ip>`，`User=<lxc-user>`，`Port=7722`，`IdentityFile=~/.ssh/<lxc-user>`；未发现 cloudflared 中间层
- 中继机仓库副本: `<relay>/CodexMonitor` HEAD `dd61b9a`；`<relay>/openvla-oft` HEAD `e4287e9`；`<relay>/robotics_ws/coacd_autofit` HEAD `f475a5a`；没有 `ConvexWarp-MJ` 副本
- 访问 GitHub 的方式: 当前只见普通 HTTPS；没有 `gh`、没有 GitHub 凭据文件、没有可用的 GitHub credential
- 工具版本: rsync=3.2.7; hf=无; huggingface_hub=无; gh=无; pv=无; sha256sum=9.4; python3=3.13.13; git=2.43.0

### A2 代码流动

- GitHub → LXC: 未找到同步脚本或 rsync/scp 痕迹；LXC `.bash_history` 只见到 `git clone https://github.com/moojink/openvla-oft.git`。结论：现有代码如何进 LXC 的证据不足，推断为人工同步或外部操作
- LXC → GitHub: 未找到自动推送痕迹；`<lxc>/ConvexWarp-MJ` 的 remote 是 `https://github.com/sparkle2820/ConvexWarp-MJ.git`，但本机拉取该仓库失败，无法进一步验证
- 分支 / PR 习惯: `<lxc>/ConvexWarp-MJ` 本地只有 `main`；`git log --merges --oneline | head` 无输出；是否走 PR 未知
- 找到的 HANDOFF / 同步脚本: 只有 `<lxc>/lingbot-va/script/run_launch_va_server_sync.sh`，与本项目无关；没有 `HANDOFF_*.md`

### A3 同事在跑的工作

- GPU 进程: 7 个 `python <lxc>/w3_gs_service.py ...`，每个 352 MiB；GPU0 724 MiB / 24576 MiB，GPU1 1796 MiB / 24576 MiB
- 活跃 socket: `/tmp/w3_gs_smoke.sock`、`/tmp/w3_gs_gsplat5.sock`、`/tmp/w3_gs_gsplat20.sock`、`/tmp/w3_gs_gsplat20_mj313.sock`、`/tmp/w3_gs_gsplat1_mj313_gpu*.sock`、`/tmp/w4_gs_w4_gsplat_t7.sock`
- 近 48h 活跃目录: `<lxc>/geom_gate`、`<lxc>/w3_reset`、`<lxc>/mj313`、`<lxc>/w4_screen`、`<lxc>/w3_probe`、`<lxc>/stage1a_run`、`<lxc>/.cache/warp*`

## B 横向工作副本

- 中继机副本 HEAD: BLOCKED，未取得；`git clone https://github.com/sparkle2820/ConvexWarp-MJ.git <relay>/cwmj-horizontal` 报 `fatal: could not read Username for 'https://github.com': No such device or address`，rc=128
- docs 分支: BLOCKED，未取得
- LXC `<lxc>/cwmj-horizontal`: 未创建；目标目录本来不存在，本卡未对其做写入
- 回归基线: INCOMPLETE；因横向副本未建立，未执行
- 首个失败 traceback: 不适用
- 数据根: 已建；`<lxc>/embodied-data/{manifests,archives,extracted,registry,derived,data,scratch}` 七个子目录全部存在；df 显示可用 177 GiB
- 同事副本 status 行数（结束时）: 40，与开始时 40 一致

## C 传输演练

- C1 中继机直连 HF: 连 SSH 时=`curl: (35) Recv failure: Connection reset by peer`，http_code=000，time=0.434950s；断开时=未测试（按规则 4 不自行切换，改列负责人步骤）
- C1 PartNetMobility API 摘要: 同一连接 reset，未取得 API 内容
- C2 revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`；文件数=2；字节=1,355,921（另有 SHA256SUMS 242 字节）
- C3 速度=11.15 MB/s；续传: PASS；sha256 一致: 是
- C4 sha256 -c: `./config.json: OK`、`./<gpt2-vocab-file>: OK`
- C5 manifest 路径: `<lxc>/embodied-data/scratch/pnm-rehearsal/manifest.json`

## D 操作手册

- 已附 `PNM-操作手册.md`
- 未能实测的项: 中继机断开当前环境后的 HF 官方连通性；gated dataset 授权下载；PartNet-Mobility 实际文件数/归档大小/解压大小；正式大文件传输速度；`hf`/`huggingface-cli` 的实际登录与下载行为

## 发现的问题 / 反常

1. B 节被 GitHub 阻塞：目标仓库拉取要求交互式用户名，且中继机没有 GitHub 凭据；`github.com` 直连也超时。
2. 中继机访问官方 `huggingface.co` 被 reset；`hf-mirror.com` 只用于本次公开小文件演练，正式 gated PNM 下载未验证。
3. 任务卡 C2 的 `SHA256SUMS` 命令会把 `SHA256SUMS` 自己写进去；实测 `sha256sum -c` 报 `./SHA256SUMS: FAILED`。已改为排除自身并用临时文件写出。
4. 中继机根分区只剩约 30 GiB；正式 PNM 很可能放不下，必须先求和或改外部存储。
5. LXC 数据根已建，但与纵向同事共用同一分区；横向预算必须硬性控制在 ≤128 GiB。
6. 中继机没有 `hf`、`huggingface_hub`、`gh`、`pv`，正式流程前需要负责人安装/登录。

## 对留档方式的意见

- 每轮结束能否把 results/horizontal 提交并由中继机推到 GitHub: 建议可以，但必须等中继机获得 GitHub 写权限，且推送前先完成 LXC 侧校验
- 合适的推送时机: 每轮 H 卡完成后、上级复核前；不要把结果长期留在 LXC 未提交
- PR 能力（gh / 网页）: 中继机当前无 `gh`；只能走网页 PR，或等负责人配置 credential/CLI

## 待裁决

1. GitHub 访问凭据由哪一方提供：临时 credential、SSH key，还是由负责人手动 clone 后同步中继机？
2. 官方 HF 访问需要负责人切换到哪种网络；切换后是否保持 SSH 到 LXC 的链路可用？
3. 正式 PNM 归档放哪里：中继机扩容、外接盘、还是采用“流式同步到 LXC 后删除中继机副本”？
4. `results/horizontal` 的落档路径和提交人是否现在就定下来？
