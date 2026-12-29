"""Interactive chat commands exposed by the agent and the web client."""

CHAT_COMMANDS = {
    "/help": "查看可用指令",
    "/new": "总结记忆并清空上下文，可在指令后继续提问",
    "/clear": "清空上下文，不进行记忆总结，可在指令后继续提问",
    "/feishu-auth": "一键申请全部预设飞书权限",
    "/mcp-auth": "查看 MCP 授权状态和链接",
}
