# W6b · 录制器多外观图层：一台相机可以带不止一件资产

- 回合：`w6b-20260917T120000Z-0a3b728-recorder-layers`
- 计划条目：`GEN2SIM2REAL_落地计划_2026-09-14.md` W6 第 2 条「录制器 schema 升级为多外观层（`w2g…:85-89`）」
- 基线：main `0a3b728`
- 状态：**完成**。`appearance_recorder` 升到 schema 2，schema 1 的归档仍可读。

## 0. 结论

1. **缺口已封。** schema 1 每台相机只带一个 `RenderedAppearance` 和一个 `manifest_sha256`，所以两件资产都有渲染面的场景装不进去；W2g 只好记下抓取目标那一层并**把合成图留在外面**——因为把合成图配上单件资产的 manifest 摘要，那个字段就在说假话（`w2g-20260914T020000Z-ba35294-real-scene/decision.md` §5）。
2. **schema 2 把这两半分开记**：`appearance_layers` 是逐资产的图层（各带自己的键与摘要，顺序就是合成顺序），`composite_rgb` 是策略真正看到的那一帧。写入时**没有合成图直接拒绝**——图层是输入，不是那一帧。
3. **旧数据不作废**：schema 1 的 bundle 仍能读回，回来的是一个名为 `schema_v1_single_layer` 的图层、`composite_rgb=None`。schema 1 没记合成图，从图层里造一个出来就是在伪造策略唯一看见的东西。
4. **两个单数访问器改成拒答而不是猜**：`camera.appearance` 与 `record.appearance_manifest_digest` 在多于一层时抛异常并列出图层键。它们的每一个调用方都是在「一台相机一个外观」的年代写的，默默返回第一层会让那些代码继续跑、同时描述错的资产。

## 1. 改了什么

`pipeline/appearance/appearance_recorder.py`：

| | schema 1 | schema 2 |
|---|---|---|
| 每台相机的外观 | `appearance: RenderedAppearance` | `appearance_layers: Tuple[AppearanceLayer, ...]`（≥1，键互异） |
| 策略看到的帧 | 没记 | `composite_rgb`（写入时必需） |
| 资产身份 | 一个 `manifest_sha256` | 每层一个键 + 一个 `manifest_sha256` |
| npz 键 | 固定 7 个 | `native_rgb_{role}`、`appearance_rgb_{role}_l{i}`、`composite_rgb_{role}`，**由元数据算出后逐键精确比对** |
| 帧内版本号 | 无 | `schema_version`，读一份 npz 不必先找 bundle 清单 |

新增 `AppearanceLayer(key, appearance)`：键放在这里而不是 `RenderedAppearance` 上，因为它是**关于被描述的场景**的事实（这层是杯子、那层是碗），不是关于渲染的事实；`RenderedAppearance` 的摘要说的是「哪个产物画的」，不是「哪件资产」。

`PairedFrameRecord` 新增的校验:两台相机必须带**同样的、同序的**图层键,且每个键背后的摘要一致。顺序也要一致——顺序决定谁遮挡谁,两台相机以不同顺序合成同样的资产,不是在描述同一个场景。

## 2. 为什么 npz 的键要重算而不是放宽

schema 1 的键集是常量,读的时候先比键、再解析元数据。层数可变之后,**期望的键集就是元数据本身**,所以必须先解析元数据——但键仍然逐个精确比对,多一个数组或少一层都拒绝,而不是「读到什么算什么」。

这带来一个次生改动:`metadata_json_utf8` 的 dtype/维度校验必须跟着搬到解析函数里。否则一份 dtype 被改坏的元数据会先在 `json.loads` 炸掉,报出来的是「第 1 行第 2 列期望双引号」,而不是「元数据数组的 dtype 不对」。既有测试 `test_reader_refuses_noncanonical_npz_array_schema_after_valid_rehash[metadata-dtype]` 正是钉这条的,它先红后绿。

## 3. 测试

- 既有 `test_appearance_recorder.py`（26 项）**全部保留**,helper 改成构造一层加一张合成图,所以每项仍在量它本来要量的东西。
- 新增 `test_appearance_recorder_layers.py`（**14 项**）:多图层结构、单数访问器拒答、两台相机必须描述同一场景（含顺序与逐键摘要）、跨图层后端一致、两层往返读回、合成图不等于任何一层、缺合成图被拒、多一个数组被拒、schema 1 读回。
- `pipeline/appearance` 全套:**306 passed, 2 skipped**（本轮前 292）。
- 仓库里没有别处构造 `PairedCameraRecord` 或用 `.appearance.rgb`（grep 为空),所以改动没有外溢。

## 4. 没做的

- **没有生产者往里写多图层。** W2 的合成路径还在 `scene_composition.py`,把它接到录制器是另一件事:录制器现在能记两件资产,但还没有哪条管线在记。这是刻意的——先把格式与校验立住,再改生产者,否则两边一起动就分不清是格式错了还是生产者错了。
- schema 1 的 bundle 没有批量迁移工具(读得回,但不会重写成 schema 2)。
- `RecorderManifest` 顶层仍只有一个 `renderer_backend`:所有图层的后端必须一致,这是校验出来的,不是假设的;混后端的场景要再升一次。
