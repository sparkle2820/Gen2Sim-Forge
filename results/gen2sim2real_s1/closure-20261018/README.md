# Gen2Sim2Real阶段交付

> 输入合同说明：本目录20回合高斯面板使用grip-site姿态输入；官方末端body quaternion与其固定相差90度。该面板及论文第5.8节按此输入变体解释，官方proprio一致性以[参考帧验收与修正协议](../proprio-contract-20261018/README.md)为准。原始分数、视频和文件身份保留。

当前35页论文与56文件科学图源见[仿真研究版最终交付](../manuscript-final-20261018/README.md)。本目录保存阶段源码、冻结评测、研究资产回放包及其对应论文版本。返回[仓库首页](../../../README.md)。

## 接手入口

- [论文PDF](paper/暑研论文_生成资产与高斯混合仿真_闭环验证版.pdf)、[可编辑Word](paper/暑研论文_生成资产与高斯混合仿真_闭环验证版.docx)、[50文件科学数据图源](paper/实验数据_分析代码_图源_闭环验证版.zip)：32页、7图、12表；[排版检查](validation/manuscript.json)。
- [冻结评测入口](../../../pipeline/experiments/frozen_asset_validation/README.md)：构建、smoke、eval、分析与原始谓词合同。
- [53文件G01/A08研究回放包](replay/G01_A08_research_bundle.zip)：解压后执行包内README命令，资产依赖以相对路径解析，外部LIBERO/OpenVLA与gsplat运行时采用显式合同。[包身份](replay/bundle-build.json)。
- [20段正式高斯面板视频](paired/videos)、[4段记录动作回放](replay/videos)、[全部正式终态图](paired/figures/terminal-contact-sheet.png)。

## 已完成工作与结果

1. 混合物理与状态隔离：MuJoCo提供编译及任务语义参照，MuJoCo Warp执行并行物理；恢复操作保存相邻world持久状态。共同初态下4项目标回归通过，sibling qpos最大差1.789×10⁻⁸，原阈值1×10⁻⁵。[状态回归](validation/shared-state.json)、[实际目标回执](validation/shared-state-target-exit.json)。
2. 生成资产与CoACD：生成网格、visual、collision、纹理、尺度、质量惯量和任务wrapper绑定到具体对象；冻结构建检查纹理写入、有效碰撞和物性。CoACD承担视觉形状拟合、碰撞代理构建与条件性计算优化。[构建与评测合同](../../../pipeline/experiments/frozen_asset_validation/README.md)、[用途台账](validation/asset-admission-ledger.json)。
3. 资产替换评测：冻结六件D3t重建资产，十固定任务×五初态，共50对、100回合；原件44/50，候选42/50。这是联合资产干预，与高斯观测比较分别解释。[逐局配对](frozen-assets/paired-episodes.csv)、[统计](frozen-assets/summary.json)。
4. 高斯观测闭环：修正预乘alpha合成，验证主相机、腕相机、遮挡及实际策略输入。单任务两资产×五开发初态×两臂共20回合：G01 native5/5、GS4/5；A08两臂均4/5。10组完整初态一致，6318控制步与25272次原始区域判定复算差异0。[观测检查](validation/scene-policy-input.json)、[配对验收](paired/validation.json)、[逐局CSV](paired/figures/episodes.csv)。
5. 可迁移研究包：新进程执行四条完整记录动作，1057控制步的qpos、积分状态和qacc相对源记录最大差0，4228次谓词复算差异0，目标24个双相机样本逐像素一致。[回放验收](replay/validation.json)、[原始回放证据](replay/raw-replay-evidence.zip)。
6. 判定与视频：正式任务采用原始首次done和冻结时域。新增视频为20fps、逐动作后图像和20帧冻结停留；冻结尾帧保持物理状态。原100段O/D3t视频保留其动作前采样与30fps合同，源文件与判据身份一致。[正式面板合同](paired/protocol.json)、[归档视频审查](validation/archive-video-audit.json)。

## 复核与证据范围

本次提交前直接在当前源码执行44项评测合同测试及73项CPU/静态/合成检查，通过；1项CUDA相关检查明确跳过。Windows运行使用`PYTHONUTF8=1`。目标GPU的4项状态回归和121项外观测试使用相应已完成运行回执，源码按身份匹配。[本机合同](validation/capsule-tests.log)、[本机pytest](validation/source-tests.xml)、[目标外观回执](validation/appearance-admission.json)。

20回合是单个CPU任务、每资产五个开发初态的策略评测；四条记录动作回放属于工程复现。训练收益、非劣效、跨任务泛化和真机迁移采用独立实验单位。研究包消费者用途为private_research_replay，完整公开发行保留25项HOLD。[用途台账](validation/asset-admission-ledger.json)。

完整高斯面板原始轨迹与每次策略查询图像保存在研究运行目录`/root/gen2sim2real_paired_20261017/run02`，文件身份由对应逐回合结果及协议绑定。库内保存精简数据、正式视频、源码和验收回执；大体积运行缓冲按仓库存储约定归档。

下一项为答辩PPT的结果、图表和讲述同步；后续实验由论文的目标主张确定。
