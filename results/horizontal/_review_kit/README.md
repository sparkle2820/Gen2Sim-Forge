# `_review_kit` — 静态裁决页工具包

纯静态、无外部依赖。三个文件即可让一个普通 HTML 复核页具备「选项 + 意见 + 导出」能力：

```html
<link rel="stylesheet" href="_review_kit/review_kit.css">
...
<body data-page-id="h0y-20260917T133328Z">
  <section class="rk-item" data-item="065-a_cups"
           data-options="接受拒收|重跑|单独分析">
    <h3>065-a_cups</h3>
    <p>拒收码：COACD_REPAIR_REFUSED</p>
    <img src="overlays/065-a_cups.png">
  </section>
  ...
  <script src="_review_kit/review_kit.js"></script>
</body>
```

## 标记写法

| 属性 | 位置 | 含义 |
|---|---|---|
| `data-page-id` | `<body>` | 页面标识，进入存储键与导出文件名 |
| `class="rk-item"` | 待裁决的 `<section>` | 脚本会在这里追加选项与意见框 |
| `data-item` | 同上 | 资产 id（或任意稳定标识），导出 JSON 的键 |
| `data-options` | 同上 | 用 `|` 分隔的选项文案 |

每个 `rk-item` 会自动得到：单选按钮（来自 `data-options`）、至少 4 行且可拉伸的意见文本框、
「已保存到本机浏览器」提示。页首固定状态栏显示「已裁决 x / 共 n」，并提供导出与导入按钮。

## 保存与导出

- 每次改动写入浏览器 `localStorage`，键为 `rk:<page-id>:<item>`。
- 读写全部包在 `try/catch` 里；浏览器禁用存储时页面照常可用，页首会显示
  「本地保存不可用，请及时导出」。
- 点「导出裁决 JSON」会下载 `verdicts-<page-id>-<UTC 时间>.json`，内容：

```json
{"page_id": "...", "exported_at": "...", "items": {"<id>": {"choice": "...", "note": "..."}}}
```

- 浏览器默认把下载文件放在**中继机 `~/Downloads/`**（即
  `/home/admin001/Downloads/`）。若浏览器配置了别的下载目录，以那个为准。

## 执行方下一轮如何收取

1. 负责人导出后，把 `~/Downloads/verdicts-*.json` 交给执行方；
2. 执行方把文件放进本轮回件的 `evidence/` 下（原始文件，不改写）；
3. 复核页本身与导出的 JSON 一起进结果目录，供下一轮据此决定：
   哪些件放行、哪些重跑、哪些单独立项。

## 限制

- 只做「记录与导出」，不做任何门禁判定；裁决含义由任务卡定义。
- 存储是浏览器本地的：换浏览器或清缓存会丢，重要结论请及时导出。
