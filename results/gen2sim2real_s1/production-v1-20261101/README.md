# Gen2Sim2Real工程首版候选

首版范围是可复用的新输入生产链：整模型／API／用户素材经共用资产、视觉／碰撞、可控运镜／视频、Gaussian与场景接口，直接交给任务评测、数据或训练消费者。ConvexWarp-MJ为仓库名，核心采用独立批处理；ComfyUI为可选前端。[仓库入口](../../../README.md)、[模块使用与源码](../../../pipeline/workflow/README.md)。

## 冻结范围与证据

| 能力 | 已接受范围 | 记录 |
|---|---|---|
| 模型／素材与场景 | 已有VLM→Blender、Seed3D、混元、TRELLIS.2及Rodin/Hyper3D经Ark的共用资产路线；任务结果按原判据保存 | 配置入口与原有研究归档 |
| 属性与实例物性 | 当前支持路径自动属性卡；默认benchmark参数；显式mass／COM／central inertia／friction先验配置 | [实际完整场景消费](physics-acceptance.json) |
| 同步感知标签 | native／Gaussian、目标slot、主腕相机20帧；320原生射线与几何深度最大误差9.50e-7m | [标签接受](label-packets.json) |
| 动作关联 | 原65窗口中5窗口关联10标签帧；17批实际DataLoader读取，原样本角色保持 | [数据读取](action-label-reader.json) |
| 生成几何学习路径 | 演示辅助位姿参考提供监督，3个完整动作头共60更新并精确重载；模型预训练暴露与数据资格各有范围 | [既有工程接受](generated-geometry-learning.json) |
| 固定预算训练研究 | 一项熟悉任务／原生几何的四观察分支，12训练Job／3600更新／70远端闭环回合，默认冻结源策略 | [既有研究范围](training-utility.json) |

共用注册32核心／35组合操作。新增物性接口在完整场景中验证默认参数保持及显式0.2kg工程先验读回，两分支各8个原生控制步；0.2kg属于合成配置示例，资产真实质量为unknown。空间先验按glTF规范化与槽位已有尺度变换，质量保持声明值；惯量缺省使用原分布按质量比缩放的显式先验，中心惯量平移由inertial.pos表达。几何／Gaussian、原BDDL／判据／相机／控制器保持其原身份。

## 复现入口

```bash
python -m pip install -r pipeline/requirements-workflow-io.txt
python gen2sim.py nodes
python gen2sim.py validate examples/gen2sim/physics-benchmark_controlled.json
python gen2sim.py run examples/gen2sim/physics-benchmark_controlled.json --workspace run/default
python gen2sim.py run examples/gen2sim/physics-asset_prior.json --workspace run/prior
```

先将示例中的/REPLACE路径绑定到已就绪完整场景，并进入该场景声明的MuJoCo／LIBERO兼容环境；IO overlay只提供NumPy／Pillow／JSONSchema。采样／评测／训练使用各自真实消费者；权重、资产和凭据由外部配置提供。

测试入口为PYTHONPATH=pipeline python -m pytest -q pipeline/workflow pipeline/meta/test_scripts_index.py。LIBERO_ROOT／OPENVLA_ROOT绑定兼容的官方源码，GEN2SIM_TEST_FFMPEG绑定已有FFmpeg。发布JSON保存接受摘要与原记录身份；完整图像、轨迹及检查点原件位于项目私有交付归档。

## 后续研究层

工程冻结以当前支持的场景与数据合同为界。新增准备成本／训练效用对照、OpenUSD／SimReady互操作及原实物／相似实例的真实机器人闭环是后续研究项。既有演示辅助生成几何训练与熟悉任务观察适配证据分别保留其范围；原始生成模型差异、功能／接触失效和全部任务失败分母用于后续分析。

CPU回归通过不等于GPU/MJWarp机器人主实验或部署完成。当前源码分支交付、目标机器环境及真机效果分别接受。
