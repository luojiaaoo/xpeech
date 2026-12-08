from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any, Self

import anyio
from openai import AsyncOpenAI

from ..config.settings import Settings, settings
from ..provider.openai_provider import OpenAIProvider
from ..utils.session import create_workspace_templates
from .loop import AgentLoop
from .server.schema import InboundMessage
from .server.session_guard import SessionInbox
from .tools.mcp_search import build_tool_search
from .tools.registry import register_tools


class AgentRunner:
    """Prepare and run an agent in one user's workspace."""

    def __init__(
        self,
        user_id: str,
        *,
        config: Settings,
        not_interactive: bool = False,
        channel: str,
    ) -> None:
        self.user_id = user_id
        self.config = config
        self.not_interactive = not_interactive
        self.channel = channel
        self.user_organization: str | None = None
        self.workspace = config.path.resolve_user_workspace(user_id)
        self._agent_loop: AgentLoop | None = None

    @classmethod
    async def create(
        cls,
        user_id: str,
        *,
        openai_client: AsyncOpenAI,
        config: Settings = settings,
        not_interactive: bool = False,
        channel: str,
    ) -> Self:
        """Create a fully initialized runner for one user."""
        runner = await anyio.to_thread.run_sync(
            lambda: cls(user_id, config=config, not_interactive=not_interactive, channel=channel),
        )
        await runner._initialize(openai_client)
        return runner

    async def _initialize(self, openai_client: AsyncOpenAI) -> None:
        """Initialize the user workspace, provider, tools, and agent loop."""
        await create_workspace_templates(self.workspace)
        self.user_organization = await self.config.extra_user_info.resolve_user_organization(self.user_id)

        llm_config = self.config.llm
        provider = OpenAIProvider(
            client=openai_client,
            default_model=llm_config.default_model,
            parameters=llm_config.parameters,
            support_image=llm_config.support_image,
            support_video=llm_config.support_video,
            support_json_output=llm_config.support_json_output,
        )
        agent_loop = AgentLoop(
            provider=provider,
            workspace=self.workspace,
            channel=self.channel,
            user_organization=self.user_organization,
            mapping_tool_call_funcs=provider.mapping_tool_call_funcs,
        )
        await register_tools(
            user_id=self.user_id,
            provider=provider,
            workspace=self.workspace,
            config=self.config.tool,
            not_interactive=self.not_interactive,
            channel=self.channel,
            user_organization=self.user_organization,
        )
        if provider.deferred_mcp_search is not None:
            provider.register_function_tool(build_tool_search(provider.deferred_mcp_search, agent_loop.active_mcp_tools))
        self._agent_loop = agent_loop

    async def run(
        self,
        message: InboundMessage,
        *,
        inbox: SessionInbox | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Run an inbound message and any follow-ups delivered to its inbox."""
        if message.user_id != self.user_id:
            raise ValueError("Inbound message user_id does not match the runner user")

        if self._agent_loop is None:
            raise RuntimeError("AgentRunner must be created with AgentRunner.create()")

        async with aclosing(self._agent_loop.run(
            message=message,
            not_interactive=self.not_interactive,
            inbox=inbox,
        )) as events:
            async for event in events:
                yield event

    async def run_not_interactive(
        self,
        message: InboundMessage,
    ) -> list[dict[str, Any]]:
        """Collect a non-interactive runner's events, merging consecutive text chunks."""
        events: list[dict[str, Any]] = []
        text_chunks: list[str] = []

        async for event in self.run(message):
            context = event.get("context")
            is_text_chunk = event.get("event") in {"assistant", "thinking"} and isinstance(context, str)
            if text_chunks:
                previous_metadata = {key: value for key, value in events[-1].items() if key != "context"}
                metadata = {key: value for key, value in event.items() if key != "context"}
                if is_text_chunk and metadata == previous_metadata:
                    text_chunks.append(context)
                    continue
                events[-1]["context"] = "".join(text_chunks)
                text_chunks.clear()

            if event.get("event") in {"assistant_end", "thinking_end"}:
                continue

            events.append(event.copy())
            if is_text_chunk:
                text_chunks.append(context)

        if text_chunks:
            events[-1]["context"] = "".join(text_chunks)
        return events
