---
name: lightpanda
short_description: 动态网页读取与交互
description: 使用 Lightpanda MCP 工具，读取 JavaScript 渲染后的正文、提取列表或元数据、等待动态内容，以及定位、点击和填写页面控件。用户指定 Lightpanda，或普通 HTTP 读取无法取得所需内容时使用。
---

# Lightpanda

## 调用工具

用 `mcp__lightpanda__` 加下表中的工具名组成完整注册名，保留大小写。延迟加载时直接用 `tool_call`，例如 `{"name":"mcp__lightpanda__markdown","arguments":{"url":"https://example.com"}}`。服务配置为普通加载时，按工具列表中的完整注册名调用。

需要参数定义时，用 `tool_search` 传入完整注册名，例如 `{"query":"mcp__lightpanda__markdown"}`。也可用 `lightpanda <关键词>` 限定在该服务内查找，按结果中 `tools` 的 `parameters` 填写参数。查询无命中时，查看 `list_deferred_or_unready_mcp_servers` 返回的状态。若为 `connecting`，待发现完成后重试。服务不可用时，普通网页正文可改用 `web_fetch`。

## 选择工具

| 任务 | 工具名 | 用法 |
| --- | --- | --- |
| 读网页正文 | `markdown` | 传 `url` 一次完成导航和读取。已打开页面时省略 `url`，用 `selector` 缩小范围，或用 `maxBytes` 限制输出。 |
| 读 HTML 属性或原始 DOM | `html` | 可传 `url` 直接读取，也可用 `selector` 读取局部。 |
| 获取页面链接 | `links` | 返回可见链接的文字和绝对地址，可传 `url` 和 `limit`。 |
| 获取页面元数据 | `structuredData` | 提取页面声明的 JSON-LD、Open Graph、Microdata 等，可直接传 `url`。 |
| 打开页面并保留状态 | `goto` | 传 `url`。后续可在当前页提取数据或操作控件。 |
| 提取页面字段或重复列表 | `extract` | 目标页未打开时先调用 `goto`。`schema` 用输出字段名映射 CSS 选择器，例如 `{"schema":{"title":"h1","items":[".result-title"]}}`。选择器不确定时先检查页面结构。 |
| 等待目标元素出现 | `waitForSelector` | 传目标元素的 CSS `selector`。 |
| 等待页面加载 | `waitForState` | 页面仍在加载且缺少稳定选择器时，传 `{"state":"networkidle"}`，完成后重读当前页。 |
| 查找已知控件 | `findElement` | 打开页面后，按控件的 `role` 或可访问名称 `name` 查找。 |
| 查看页面结构 | `tree` | 可传 `url` 导航，用 `maxDepth` 限制深度，或用 `backendNodeId` 查看子树。 |
| 获取节点的 CSS 选择器 | `nodeDetails` | 传 `backendNodeId`。 |
| 点击控件 | `click` | 传 `selector` 或 `backendNodeId`。 |
| 填写文本 | `fill` | 指定目标，再传文本 `value`。 |
| 选择下拉选项 | `selectOption` | 指定目标，再传选项的 `value`。 |
| 勾选或取消勾选 | `setChecked` | 指定目标，再传布尔值 `checked`。 |
| 按键 | `press` | 传 `key`，可指定目标。 |
| 滚动后读取懒加载内容 | `scroll` | `x`、`y` 是绝对位置。滚动局部容器时指定 `selector` 或 `backendNodeId`，随后检查新内容。 |

可用 CSS `selector` 或定位结果里的 `backendNodeId` 指定目标。同一页面上的定位、操作和读取按顺序执行。交互后的读取省略 `url`，以保留当前页面状态。页面变化后先检查结果，再决定下一步以及是否需要重新定位元素。

需要检查表单、调试脚本、下载文件、查看布局或运行 PandaScript 时，读 [补充工具](references/mcp-tools.md) 选择具体工具。
