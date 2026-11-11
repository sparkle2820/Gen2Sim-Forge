# Gen2Sim2Real 当前生产进度

项目面向手边真实物体缺少开源3D资产的需求，组合用户素材、生成模型与API，生产任务相关仿真proxy与训练场景；后续在原实物及留出的相似实例上验证迁移，数字资产无需打印。新输入由独立批处理核心进入统一资产、可控相机、视频、Gaussian、完整场景和任务／数据消费者；ComfyUI作为可选图编辑与提交前端。当前默认采用三个CPU LP4准备槽与一个GPU拟合槽。原生队列已支持类型化不可变产物交接、CPU任务槽、节点计时与失败隔离；NVIDIA EGL渲染作为可选配置保留。

## 实现与验收入口

| 主线 | 当前功能与实际证据 | 入口 |
|---|---|---|
| 可组合批处理 | 新输入Job、submission编译、ready queue、隔离CPU item进程、命名导出与恢复；本轮源码回归见测试摘要 | [模块与命令](../../../pipeline/workflow/README.md)、[测试摘要](validation.json) |
| 结构化资产 | visual／collision／Gaussian引用与属性卡绑定；每字段保存来源、单位、坐标和不确定性；场景实例物性独立记录 | [属性合同实现](../../../pipeline/workflow/asset_metadata.py)、[工程验收](../production-v1-20261101/README.md) |
| 可控运镜、视频与Gaussian | R079同三资产三对批次完成36/36队列任务，18份视频均完整解码24帧；18份Gaussian为4000点／1600更新／seed7，数值有限且导出重载差0 | [消费者摘要](acceptance-summary.json)、[类型化交接](../../../pipeline/workflow/artifact_handoff.py) |
| 完整任务／数据消费 | 已有完整机器人场景、原任务判据、native／Gaussian标签与动作关联；任务失败按原结果保留 | [首版消费证据](../production-v1-20261101/README.md)、[同刻观察复用](../local-render-reuse-20261102/README.md) |
| 输入与物性来源 | PhysX faucet使用模型声明尺度／语义，Rodin milk经Ark渠道生成，Seed3D为accepted-derived；来源、坐标变换和属性声明随输入传递 | [CPU提交](submission-cpu-lp4.json)、[几何物性先验](../../../pipeline/workflow/geometry_prior.py) |

几何先验从闭合定向米制网格与显式密度区间计算均质体积、COM、质量和中心惯量。密度、材料、模型尺度及benchmark继承参数按各自来源记录；真实物体参数由实际测量支持。此处提交沿用既有输入声明，不把模型估计或场景参数升格为实测资产事实。

## 本机匹配比较与采用决定

R076仅把三个CPU槽的`LP_NUM_THREADS`由1改为4，三对完整六任务批次的平均控制器墙钟由30.059秒降至24.080秒，约减少19.89%；GPU槽未变。每对三个资产的198份观察文件逐字节相同。Gaussian拟合参数存在既有GPU非确定性，同一部署重复运行也有相同的差异模式。[配对CSV](r076-pairs.csv)、[身份与消费者摘要](acceptance-summary.json)。

R079固定同三资产、24训练／8留出视角、256²、12fps／2秒、4000点／1600更新／seed7，按AB、BA、AB顺序在新工作区比较CPU LP4与NVIDIA EGL。CPU臂平均24.762秒，GPU臂30.094秒，整批增加21.53%；GPU槽占用由0.005372小时增至0.007780小时。渲染节点总耗时均值从16.152秒降至6.997秒，但渲染／视频／拟合共用一个GPU槽，CPU准备与GPU拟合的重叠随之减少。因此保留CPU LP4默认。[配对CSV](r079-pairs.csv)、[节点区间](acceptance-summary.json)。

![三对完整批次的墙钟和GPU槽占用](figures/paired-batches.png)

图中每条线为同三资产的一对完整批次。GPU槽占用从分配到释放，包含启动与轮询；它与GPU活跃计算时间不同。完整墙钟来自ready queue控制器，调用进程墙钟另存。测量仅含本机RTX4070TiSUPER，远程连接、传输与排队不计入该性能对照。[R图源](figures/plot.R)、[图数据](figures/figure_data.csv)。

GPU臂核验实际`EGL_VENDOR=NVIDIA`，全部32视角相机矩阵／内参与来源合同保持一致。三对各资产mask IoU均为1；不同光栅器RGB平均绝对差约0.148/255。两臂新增API调用、下载与缓存命中均为0。原始记录身份见[来源摘要](evidence-provenance.json)；本目录保留复核所需小表和摘要，完整产物沿用项目证据归档。

## 复用配置

[CPU LP4 submission](submission-cpu-lp4.json)与[GPU EGL submission](submission-gpu-egl.json)使用既有`$data`／`$binding`接口，预算、输入声明和拟合设置与实际测量一致。[deployment.example.json](deployment.example.json)提供三个CPU槽与一个GPU槽的本地绑定模板；将其中`/ABSOLUTE/...`改为已就绪解释器、仓库、FFmpeg、工作区与输入根目录。`project_inputs`需保留提交中列出的三个GLB及来源证据的相对目录。权重与GLB由用户输入／外部资产库提供。

```bash
export PYTHONPATH="$PWD/pipeline:$LIBERO_ROOT:$OPENVLA_ROOT"
progress=results/gen2sim2real_s1/production-progress-20261111
python gen2sim.py compile-submission "$progress/submission-cpu-lp4.json" --deployment deployment.local.json --output run/compiled-cpu
python gen2sim.py publish-submission run/compiled-cpu
python gen2sim.py run-ready-queue run/compiled-cpu/queue.json --workspace run/controller-cpu
```

主Job使用已兼容的原生MuJoCo3.13环境；`gaussian_python`绑定独立的PyTorch2.5.1／gsplat1.5.3环境。GPU EGL例须给GPU槽配置`MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、`MUJOCO_EGL_DEVICE_ID=0`、`GEN2SIM_EXPECT_EGL_VENDOR=NVIDIA`及系统已可用的NVIDIA EGL ICD。源码会拒绝非NVIDIA上下文；环境与驱动安装由部署侧负责。性能采用决定与测量配置分开保存，GPU例编译通过代表配置合同可用。

数字资产消费、训练效用与真实迁移分别验收；原实物及留出的相似真实物体闭环仍是后续核心证据层。功能门禁F保持report-only隔离，F1完整回件待补齐；CPU回归通过不等于GPU/MJWarp主实验或部署完成，后者由[Issue #4](https://github.com/sparkle2820/ConvexWarp-MJ/issues/4)独立接受。
