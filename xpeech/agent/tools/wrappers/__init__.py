"""统一注册内置和 MCP 工具，按需组合后台等待与执行确认。"""

from collections.abc import Callable
from typing import Any

from .background import build_yield_tool, wait_tool, yield_tool_schema
from .execution_request import (
    ExecutionConfirmationParam,
    ExecutionDecision,
    build_execution_request_tool,
    execution_request_schema,
)

__all__ = ["ExecutionConfirmationParam", "ExecutionDecision", "register_tool", "wait_tool"]


def register_tool(
    provider: Any,
    function: Callable,
    *,
    background: bool = False,
    yield_time_ms: int | None = None,
    requires_confirmation: ExecutionConfirmationParam | None = None,
    not_interactive: bool = False,
    mcp_schema: dict[str, Any] | None = None,
    defer_loading: bool = False,
) -> None:
    """默认直接注册。background=True 允许模型指定等待时间，传入 yield_time_ms 则固定等待时间。

    传入空的 ExecutionConfirmationParam() 表示每次都询问，非交互会话跳过这类工具。
    提供 mcp_schema 时同步扩展远端工具定义，保留原始名称和延迟加载设置。
    """
    if not_interactive and requires_confirmation is not None and requires_confirmation.always_confirm:
        return

    tool = function
    use_background = background or yield_time_ms is not None
    if use_background and mcp_schema is not None:
        # 远端已声明的 yield_time_ms 属于业务参数，不能被等待包装器截获。
        parameters = mcp_schema["function"].get("parameters")
        use_background = parameters is not None and "yield_time_ms" not in parameters.get("properties", {})

    if use_background:
        tool = build_yield_tool(tool, yield_time_ms=yield_time_ms)
        if mcp_schema is not None:
            tool.mcp_original_name = function.mcp_original_name
            if yield_time_ms is None:
                mcp_schema = yield_tool_schema(mcp_schema)

    # 确认始终在最外层，获准后才能创建后台任务。
    if requires_confirmation is not None:
        tool = build_execution_request_tool(tool, requires_confirmation, not_interactive=not_interactive)
        if mcp_schema is not None:
            tool.mcp_original_name = function.mcp_original_name
            mcp_schema = execution_request_schema(mcp_schema, requires_confirmation=requires_confirmation)

    if mcp_schema is None:
        provider.register_function_tool(tool)
    else:
        provider.register_mcp_tool(tool, tool_json=mcp_schema, defer_loading=defer_loading)
