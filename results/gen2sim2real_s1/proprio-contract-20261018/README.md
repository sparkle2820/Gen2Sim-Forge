# 末端proprio参考帧合同

官方robosuite传感器`eef_quat`读取`self.sim.data.get_body_xquat(self.robot_model.eef_name)`，按wxyz转换为xyzw，交给官方`quat2axisangle`。位置取grip_site，夹爪取相应qpos；姿态使用end-effector body参考帧。[安装源码](official-sensor-source.json)

归档20回合观测器的`Observer.proprio()`使用grip_site的旋转矩阵。在12个真实状态中，site与官方body姿态的相对旋转恒为90度，矩阵变化最大8.89e-16。这个差异属于输入参考帧，而非轴角向量的符号表示。[状态测量](frame-analysis.json)

对安装的官方`prepare_observation`状态表达式执行真实环境对照，覆盖12个保存状态及8个非零动作后的状态：归档方法20/20不匹配；修正方法20/20逐值匹配，最大差0。修正读取body quaternion并保留其符号，位置、夹爪和原始成功谓词各自保持定义。[红绿验收](oracle.json)、[可执行探针](oracle_probe.py)、[修正源码](corrected-paired-runner.py)

归档面板的G01 native5/5、GS4/5及A08各4/5描述grip-site姿态输入变体，其原始结果和视频保留身份。官方proprio合同下的完整20回合采用[冻结修正协议](corrected-protocol.json)，运行目录为`/root/gen2sim2real_proprio_20261018/run01`，当前状态COMPLETE，20回合均满足原始任务成功定义；G01与A08的native/GS四组均为5/5。独立复算6,198控制步和24,792次原始区域判定，差异为0；129份权重身份和BDDL一致，20段视频解码及20fps动作后时序通过。[全量验收](validation.json)、[原始源码与谓词复算](input-validation.json)、[逐回合数据](figures/episodes.csv)、[20段录像](paired-media.zip)。

冻结六件资产的50对CPU评测调用原始OFT`prepare_observation`，独立于该观测器；四条固定动作迁移回放检验给定动作下的物理与渲染，统计单位与策略推理分别定义。[阶段交付](../closure-20261018/README.md)

运行`python -B oracle_probe.py`复现实际安装环境下的参考帧检查；LIBERO、robosuite、MuJoCo及OFT路径按探针记录的研究运行时定位。返回[仓库首页](../../../README.md)。

原始数组与全部运行源码归档179,017,722字节，冻结目录为`/root/gen2sim2real_proprio_20261018/run01`，本机Check第20专题保存`paired-data.zip`与媒体。[终态总览](figures/terminal-contact-sheet.png)。

原生/高斯离线动作头训练试点及其负向开发验证结果见[训练试点](../offline-head-pilot-20261018/README.md)。
