---
name: mcp-client
short_description: 直连 MCP 服务并调用工具
description: 通过 Shell 直接连接用户指定的 MCP 服务，列出工具、查看参数或执行调用。适用于提供了 MCP URL 或可信 stdio 启动命令、希望按需使用服务的任务。
---

# 直接调用 MCP

使用 `shell` 运行本技能的 `scripts/mcp_client.py`。将下面的 `<技能目录>` 替换为 `read_skill` 首行给出的 Base directory。`uv` 首次运行时会从沙盒配置的 Python 包源安装并缓存脚本依赖。

```bash
script='<技能目录>/scripts/mcp_client.py'
url='https://mcp.example.com/mcp'

uv run --no-project --script "$script" list --url "$url"
uv run --no-project --script "$script" describe search --url "$url"
uv run --no-project --script "$script" call search --url "$url" --arguments '{"query":"示例"}'
```

- `list` 返回工具原始名称和说明。选定工具后，用 `describe <名称>` 获取 `inputSchema`，再用原始名称调用 `call <名称>`。已知工具名称和参数时可直接调用。
- 远程服务默认使用 Streamable HTTP。URL 路径以 `/sse` 结尾时默认使用旧版 SSE，也可用 `--transport sse` 或 `--transport streamable-http` 显式指定。
- stdio 服务用 `--stdio <程序> [参数...]` 替代 `--url`，放在命令最后。例如 `uv run --no-project --script "$script" list --stdio node ./mcp-server.js`。只启动用户授权的可信程序，程序在当前 Shell 沙盒和工作目录内运行。需要额外环境变量时，可通过 `--env-file <路径>` 传入字符串字典。
- `call` 的参数是 JSON 对象。复杂参数先保存到文件，再用 `--arguments @参数文件.json` 读取。结果以 JSON 写入 stdout，保留 `content`、`structuredContent` 和 `isError` 等 MCP 字段。工具返回 `isError: true` 时仍输出结果，退出码为 `1`。结果过长时可通过 Shell 重定向到工作区文件再按需读取。
- 每次运行各自初始化并关闭 MCP 连接，适合独立调用。`--timeout <秒>` 默认为 60 秒，包含连接、握手和执行。调大时也为 Shell 命令留出依赖安装和清理时间。调用超时或连接中断后，先确认有副作用的操作是否生效，再决定是否重试。

## 远程服务认证

Bearer 认证只需传令牌本身。其他认证方式或自定义头可重复传 `--header`。

```bash
uv run --no-project --script "$script" list --url "$url" --bearer-token "$MCP_TOKEN"
uv run --no-project --script "$script" list --url "$url" --header "X-API-Key: $MCP_API_KEY" --header 'X-Tenant: demo'
```

`--headers-file <路径>` 接受由字符串键和值组成的 JSON 对象。请求头名称忽略大小写，命令行头覆盖文件中的同名头，同名 `--header` 以最后一次为准，`--bearer-token` 优先设置 `Authorization`。向可信的 HTTPS 地址发送凭据。示例假定环境变量已设置，需要避免凭据出现在进程参数时使用请求头文件。

直连只用于用户授权的服务和任务范围，凭据由调用方提供。已由 Xpeech 注册的工具使用平台提供的入口，以执行相应的通道过滤、工具白名单和用户确认规则。需要读取或变更外部数据时，沿用当前任务的授权范围。
