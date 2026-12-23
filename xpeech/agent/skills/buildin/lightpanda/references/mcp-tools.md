# Lightpanda MCP 补充工具

使用 Docker 固定的 Lightpanda 版本 `1.0.10`。工具注册名由 `mcp__lightpanda__` 加下表中的工具名组成，按当前任务精确激活。

| 任务 | 工具名 | 用法 |
| --- | --- | --- |
| 检查表单 | `detectForms` | 列出字段、必填项和选项，可传 `url`。用 `includeValidation` 查看验证信息。 |
| 找所有可操作元素 | `interactiveElements` | 列出可操作控件及节点 ID，可传 `url`。 |
| 悬停展开菜单或提示 | `hover` | 传 `selector` 或 `backendNodeId`。悬停后读取页面以确定新出现的控件。 |
| 等待特定 JavaScript 条件 | `waitForScript` | `script` 是需要变为真值的表达式。能用 CSS 表达的等待条件直接用 `waitForSelector`。 |
| 运行页面逻辑 | `evaluate` | `script` 在当前页面执行，可传 `url` 先导航。读取字段时优先用 `extract`，需要交互时优先调用对应动作。 |
| 核对当前地址或跳转 | `getUrl` | 读取当前页面地址。 |
| 查看或切换窗口 | `popups` | 列出窗口，可用 `follow` 切换。 |
| 查看页面日志 | `consoleLogs` | 读取并清空缓冲的页面日志。 |
| 查看简化布局 | `screenshot` | `mode` 可用 `reader` 或 `layout`，分别查看排版后的文字或布局框。需要保留图片时传工作区内的相对 `path`。 |
| 下载文件 | `download` | 打开页面后，传文件 `url` 和工作区内的相对 `path`。请求沿用浏览器会话的 Cookie。 |
| 搜索网页 | `search` | 传 `query`，返回搜索结果的标题、链接和摘要。需访问某条结果时，再用所需工具打开它的 URL。 |
| 检查 Cookie | `getCookies` | 可按当前域名或指定 `url` 查看 Cookie。 |
| 检查浏览器环境变量 | `getEnv` | 检查 `$LP_*` 环境变量是否已设置。 |
| 登录 | `login` | 使用 `$LP_*` 凭据占位符。需要决策模型时依赖对应的服务端配置。 |
| 处理 Cookie 提示 | `acceptCookies` | 需要决策模型时依赖对应的服务端配置。 |
| 分类页面 | `classify` | 依赖服务端配置的决策模型。 |
| 查看页面提供的 WebMCP 工具 | `pageTools` | 读取当前页面公开的工具和参数。 |
| 调用页面提供的 WebMCP 工具 | `callPageTool` | 确定要调用的工具后再激活，按页面提供的参数定义构造调用。 |
| 保存浏览器脚本 | `save` | 将 `script` 写到相对 `path`。 |
| 执行浏览器脚本 | `run` | 执行传入的 `script` 或已保存的 `path`。 |
| 新建浏览器会话 | `session_new` | 仅支持 HTTP 模式。 |
| 列出浏览器会话 | `session_list` | 仅支持 HTTP 模式。 |
| 关闭浏览器会话 | `session_close` | 仅支持 HTTP 模式。 |

Xpeech 的 Lightpanda 示例配置使用 stdio 的默认会话。

工具定义见 [Lightpanda 1.0.10 源码](https://gitee.com/luojiaaoo/browser/tree/1.0.10/src) 和 [Lightpanda MCP 文档](https://lightpanda.io/docs/reference/mcp-tools)。
