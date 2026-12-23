# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp==1.28.1", "httpx>=0.28.1,<1"]
# ///

"""List, describe, and call tools on an MCP server without registering it."""

import argparse
import asyncio
import json
import math
import re
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client


def parse_header(raw: str) -> tuple[str, str]:
    name, separator, value = raw.partition(":")
    name = name.strip()
    if not separator or not re.fullmatch(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+", name):
        raise argparse.ArgumentTypeError("expected NAME: VALUE with a valid HTTP header name")
    if "\r" in value or "\n" in value:
        raise argparse.ArgumentTypeError("HTTP header values must be on one line")
    return name.lower(), value.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "describe", "call"))
    parser.add_argument("tool", nargs="?", help="Original MCP tool name for describe or call")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--url", help="Remote MCP endpoint")
    target.add_argument(
        "--stdio", nargs=argparse.REMAINDER, metavar="COMMAND",
        help="Server command and arguments (must come last)",
    )
    parser.add_argument(
        "--transport", choices=("streamable-http", "sse"), help="Override remote transport detection",
    )
    parser.add_argument(
        "--header", action="append", type=parse_header, default=[], metavar="NAME: VALUE",
        help="Add an HTTP request header (repeatable, overrides --headers-file)",
    )
    parser.add_argument(
        "--bearer-token", metavar="TOKEN", help="Send Authorization: Bearer TOKEN (overrides other Authorization headers)",
    )
    parser.add_argument("--headers-file", type=Path, help="JSON object of HTTP header names and values")
    parser.add_argument("--env-file", type=Path, help="JSON object of extra stdio server environment variables")
    parser.add_argument("--arguments", metavar="JSON|@FILE", help="JSON object of call arguments")
    parser.add_argument("--timeout", type=float, default=60.0, help="Request deadline in seconds (default: 60)")
    args = parser.parse_args()

    if args.action == "list" and args.tool is not None:
        parser.error("list takes no tool name")
    if args.action != "list" and not args.tool:
        parser.error(f"{args.action} requires a tool name")
    if args.action != "call" and args.arguments is not None:
        parser.error("--arguments requires call")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite positive number")
    if args.stdio == []:
        parser.error("--stdio requires a server command")
    if args.stdio and (args.transport or args.headers_file or args.header or args.bearer_token is not None):
        parser.error("--transport, --header, --bearer-token and --headers-file require --url")
    if args.bearer_token is not None and not re.fullmatch(r"[!-~]+", args.bearer_token):
        parser.error("--bearer-token requires a non-empty token without whitespace or the Bearer prefix")
    if args.env_file and not args.stdio:
        parser.error("--env-file requires --stdio")
    return args


def json_object(value: str, option: str) -> dict[str, Any]:
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{option}: {exc}") from None
    if not isinstance(decoded, dict):
        raise ValueError(f"{option} must contain a JSON object")
    return decoded


def load_string_mapping(path: Path | None, option: str) -> dict[str, str] | None:
    if path is None:
        return None
    values = json_object(path.read_text(encoding="utf-8"), option)
    if any(not isinstance(value, str) for value in values.values()):
        raise ValueError(f"{option} values must be strings")
    return values


def load_http_headers(args: argparse.Namespace) -> dict[str, str]:
    file_headers = load_string_mapping(args.headers_file, "--headers-file") or {}
    headers = {name.lower(): value for name, value in file_headers.items()}
    headers.update(args.header)
    if args.bearer_token is not None:
        headers["authorization"] = f"Bearer {args.bearer_token}"
    return headers


async def iter_tools(session: ClientSession) -> AsyncIterator[types.Tool]:
    cursor = None
    seen_cursors = set()
    while True:
        page = await session.list_tools(params=types.PaginatedRequestParams(cursor=cursor))
        for tool in page.tools:
            yield tool
        cursor = page.nextCursor
        if cursor is None:
            return
        if cursor in seen_cursors:
            raise RuntimeError("MCP server repeated a tool list cursor")
        seen_cursors.add(cursor)


async def invoke(args: argparse.Namespace, tool_arguments: dict[str, Any]) -> tuple[Any, int]:
    async with AsyncExitStack() as stack:
        if args.stdio:
            command, *server_args = args.stdio
            server = StdioServerParameters(
                command=command,
                args=server_args,
                env=load_string_mapping(args.env_file, "--env-file"),
            )
            read, write = await stack.enter_async_context(stdio_client(server))
        else:
            url = httpx.URL(args.url)
            if url.scheme not in {"http", "https"} or not url.host or url.userinfo or url.fragment:
                raise ValueError("--url must be an HTTP(S) endpoint without credentials or a fragment")
            headers = load_http_headers(args)
            transport = args.transport or ("sse" if url.path.rstrip("/").endswith("/sse") else "streamable-http")
            if transport == "sse":
                read, write = await stack.enter_async_context(sse_client(
                    str(url), headers=headers, timeout=args.timeout, sse_read_timeout=args.timeout,
                    httpx_client_factory=httpx.AsyncClient,
                ))
            else:
                client = await stack.enter_async_context(httpx.AsyncClient(headers=headers, timeout=args.timeout))
                read, write, _ = await stack.enter_async_context(streamable_http_client(str(url), http_client=client))

        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        if args.action == "call":
            result = await session.call_tool(args.tool, arguments=tool_arguments)
            return result.model_dump(mode="json", by_alias=True, exclude_none=True), int(result.isError)

        if args.action == "describe":
            async for tool in iter_tools(session):
                if tool.name == args.tool:
                    return tool.model_dump(mode="json", by_alias=True, exclude_none=True), 0
            raise ValueError(f"MCP tool not found: {args.tool}")

        tools = [{"name": tool.name, "description": tool.description} async for tool in iter_tools(session)]
        return {"tools": tools}, 0


async def run(args: argparse.Namespace) -> tuple[Any, int]:
    arguments = args.arguments if args.arguments is not None else "{}"
    if arguments.startswith("@"):
        arguments = Path(arguments[1:]).read_text(encoding="utf-8")
    tool_arguments = json_object(arguments, "--arguments")

    deadline = asyncio.timeout(args.timeout)
    try:
        async with deadline:
            return await invoke(args, tool_arguments)
    except Exception as exc:
        # A transport may raise a stream error while unwinding a timed-out request.
        if deadline.expired():
            raise TimeoutError from exc
        raise


def main() -> int:
    args = parse_args()
    try:
        output, status = asyncio.run(run(args))
    except Exception as exc:
        while isinstance(exc, ExceptionGroup):
            exc = exc.exceptions[0]
        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            message = f"MCP request timed out after {args.timeout:g} seconds"
        elif isinstance(exc, httpx.HTTPStatusError):
            message = f"MCP endpoint returned HTTP {exc.response.status_code}"
        else:
            message = str(exc) or type(exc).__name__
        print(message, file=sys.stderr)
        return 1

    print(json.dumps(output, ensure_ascii=False))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
