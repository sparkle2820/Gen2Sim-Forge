# 原生与高斯离线动作头训练试点

48个专家状态窗口按轨迹分为24训练与24开发验证。两臂以同初始化、同批次顺序各更新官方L1RegressionActionHead100次；VLM和proprio投影器冻结。数据来自原始LIBERO任务0物理及同源A08高斯外观。[数据代码与预测](training-evidence.zip)、[独立复算](validation.json)

初始化在native/GS开发目标的L1为0.09129349/0.09604325；native训练头为0.09344435/0.09852561，GS训练头为0.09402285/0.09868991。固定训练集误差下降、开发误差上升。结果支持执行链路与小样本拟合，训练收益取决于后续共同目标的闭环实验。[保存权重重载诊断](fixed-split-diagnostic.json)、[R曲线](figures/head-pilot.svg)、[实验计划](下一步实验计划.md)

192张图像身份、窗口边界、时间与状态、动作归一化、200次有限非零梯度和六组验证预测独立检查通过。开发划分按这次更新的轨迹定义，上游预训练数据暴露随原检查点继承。scope为单seed冻结特征动作头试点。[验收](validation.json)

检查点各约604MB，保存在远端，具体位置、大小、SHA256与数值身份见[定位表](checkpoint-locators.json)。数据包中的protocol.json保存观察器来源的策略面板配置，本次训练按pilot-plan.json执行。解压数据包至本目录raw/后运行`python verify_local.py`和`Rscript plot_results.R <本目录绝对路径>`。

正式proprio策略面板单独报告20回合，记录动作回放单独计为工程证据。[策略面板](../proprio-contract-20261018/README.md)、[仓库首页](../../../README.md)
