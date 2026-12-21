from __future__ import annotations

import json
import re
from contextlib import AsyncExitStack
from dataclasses import replace
from itertools import chain
from pathlib import Path
from typing import Any

import anyio
from async_lru import alru_cache
from lark_channel import (
    FileContent,
    FolderContent,
    ImageContent,
    InboundMessage,
    InteractiveContent,
    MediaContent,
    MergeForwardContent,
    PostContent,
    TextContent,
    flatten_content,
    parse_message_content,
)
from lark_channel.api.contact.v3.model.get_user_request import GetUserRequest
from lark_channel.channel.normalize.mentions import extract_mentions, resolve_mentions
from loguru import logger

from ....utils.helper import stack_ensure_aclosing
from ..schema import FileData, Message, TextData
from .channel import XpeechFeishuChannel
from .config import FEISHU_CACHE_DIR, FEISHU_USER_CACHE_TTL_SECONDS
from .delivery import ensure_send_success
from .folder import archive_message_folder


class UnsupportedFeishuMessageError(ValueError):
    """表示当前适配器不支持该飞书消息。"""


def _normalize_forwarded_content(content: MergeForwardContent) -> MergeForwardContent:
    items = []
    for item in content.items:
        child = item.content
        if isinstance(child, MergeForwardContent):
            child = _normalize_forwarded_content(child)
        elif isinstance(child, TextContent):
            # Feishu numbers @ placeholders independently in each child message.
            mentions = extract_mentions(item.raw.get("mentions"))
            child = replace(child, text=resolve_mentions(child.text, mentions))
        elif isinstance(child, PostContent) and "content_v2" in child.post and "content" not in child.post:
            # The SDK recognizes a top-level post document by its content key.
            child = replace(child, post={**child.post, "content": child.post["content_v2"]})
        items.append(replace(item, content=child))
    return replace(content, items=items)


def _render_forwarded_content(message_id: str, content: MergeForwardContent) -> str:
    text, attachments = flatten_content(_normalize_forwarded_content(content))
    text += (
        "\n\n如果本轮任务需要读取转发消息中的飞书链接（如多维表格、在线文档、电子表格或知识库），"
        "请查阅对应的飞书技能，并通过 `lark-cli` 主动获取内容。"
    )
    attachment_refs = []
    for attachment in attachments:
        if attachment.type not in {"image", "file", "audio", "video"}:
            continue
        # IM resource downloads for merged forwards use the outer message ID.
        ref = {
            "message_id": message_id,
            "file_key": attachment.file_key,
            "type": "image" if attachment.type == "image" else "file",
        }
        if attachment.file_name:
            ref["file_name"] = attachment.file_name
        attachment_refs.append(ref)
    if attachment_refs:
        text += (
            "\n\n如果需要读取附件内容，请查阅 `lark-im` 技能，并通过 `lark-cli` 主动下载。"
            "\n\n飞书合并转发附件引用\n"
            + json.dumps(attachment_refs, ensure_ascii=False)
        )
    return text


class FeishuInbound:
    """解析发送者身份，并将飞书入站消息转换为统一格式。"""

    def __init__(self, channel: XpeechFeishuChannel):
        self.channel = channel

    @alru_cache(maxsize=2048, ttl=FEISHU_USER_CACHE_TTL_SECONDS)
    async def get_user_identity(self, open_id: str) -> tuple[str, str | None]:
        if not open_id:
            raise RuntimeError("Cannot resolve Feishu user identity without an open_id")

        request = GetUserRequest.builder().user_id(open_id).user_id_type("open_id").build()
        response = await self.channel.client.contact.v3.user.aget(request)
        if not response.success():
            raise RuntimeError(
                f"Failed to get Feishu user identity: code={response.code}, msg={response.msg}, open_id={open_id}"
            )

        user = response.data.user if response.data else None
        employee_no = user.employee_no if user else None
        if not employee_no:
            raise RuntimeError(f"Feishu user has no employee_no: open_id={open_id}")
        email = getattr(user, "email", None) or getattr(user, "enterprise_email", None) if user else None
        if not email:
            logger.warning(
                "Feishu user has no readable email; grant the user email field permission: open_id={}",
                open_id,
            )
        return employee_no, email

    async def parse_message(self, inbound_msg: InboundMessage, resources: AsyncExitStack) -> Message:
        message = await self._parse_current_message(inbound_msg, resources)
        # The SDK omits reply when parent_id equals root_id, including direct replies in private chats.
        parent_id = inbound_msg.reply.message_id if inbound_msg.reply else inbound_msg.raw.get("parent_id")
        if not parent_id or parent_id == inbound_msg.message_id or not message.content:
            return message
        if (
            len(message.content) == 1
            and isinstance(message.content[0], TextData)
            and message.content[0].text.lstrip().startswith("/")
        ):
            return message

        quote = await self._parse_quote(parent_id, message.chat_id, resources)
        message.content[:0] = quote
        return message

    async def _parse_quote(
        self, parent_id: str, chat_id: str, resources: AsyncExitStack,
    ) -> list[TextData | FileData]:
        # The SDK requests user_card_content, which includes the full CardKit body.
        unavailable = TextData(text="引用的飞书消息无法读取。")
        try:
            quote = await self.channel.fetch_quoted_context(parent_id)
            if (
                quote is None
                or quote.message_id != parent_id
                or quote.raw.get("chat_id") != chat_id
                or quote.raw.get("deleted")
            ):
                logger.warning("Feishu quoted message unavailable message_id={}", parent_id)
                return [unavailable]

            content = parse_message_content(quote.content_type or "", (quote.raw.get("body") or {}).get("content"))
            if isinstance(content, InteractiveContent):
                # Some responses wrap the original card JSON in user_dsl.
                card = content.card
                if isinstance(card.get("user_dsl"), str):
                    card = json.loads(card["user_dsl"])
                card = card.get("card", card)
                if "body" not in card:
                    card = {**card, "body": {"elements": card.get("elements", [])}}
                content.card = card
            elif isinstance(content, PostContent) and "content_v2" in content.post:
                content.post.setdefault("content", content.post["content_v2"])
            if isinstance(content, MergeForwardContent):
                forward = await self.channel.fetch_merge_forward(parent_id)
                if not forward.items:
                    return [unavailable]
                quoted_text = _render_forwarded_content(parent_id, forward)
                attachments = []
            else:
                quoted_text, attachments = flatten_content(content)
                mentions = extract_mentions(quote.raw.get("mentions"))
                quoted_text = resolve_mentions(quoted_text, mentions)
        except Exception:  # noqa: BLE001 - A failed quote lookup should leave the reply usable.
            logger.exception("Failed to read Feishu quoted message message_id={}", parent_id)
            return [unavailable]

        if isinstance(content, InteractiveContent) and quoted_text == "[interactive]":
            quoted_text = quote.text
        if not quoted_text.strip() and not attachments:
            return [unavailable]

        blockquote = "\n".join(f"> {line}" for line in quoted_text.splitlines())
        parts: list[TextData | FileData] = [TextData(text=f"引用的飞书消息\n{blockquote}")]
        for attachment in attachments:
            if attachment.type not in {"image", "file", "video"}:
                continue
            try:
                directory = await resources.enter_async_context(
                    anyio.TemporaryDirectory(prefix="xpeech-feishu-quote-", dir=FEISHU_CACHE_DIR),
                )
                saved_file = await self.channel.download_resource_to_file(
                    attachment.file_key,
                    resource_type=attachment.type,
                    message_id=parent_id,
                    dest_dir=Path(directory),
                    file_name=attachment.file_name,
                )
                parts.append(FileData(file=saved_file))
            except Exception:  # noqa: BLE001 - Preserve the quoted text and any remaining attachments.
                logger.exception("Failed to download Feishu quoted attachment message_id={}", parent_id)
                parts.append(TextData(text="引用的飞书消息中有附件无法下载。"))
        return parts

    async def _parse_current_message(self, inbound_msg: InboundMessage, resources: AsyncExitStack) -> Message:
        timestamp = inbound_msg.create_time // 1000

        async def _save_resource(
            message_id: str,
            file_key: str,
            resource_type: str,
            dest_dir: Path,
            file_name: str | None = None,
        ) -> Path:
            kwargs: dict[str, Any] = {
                "resource_type": resource_type,
                "message_id": message_id,
                "dest_dir": dest_dir,
            }
            if file_name:
                kwargs["file_name"] = file_name
            return await self.channel.download_resource_to_file(file_key, **kwargs)

        async def _save_folder(file_key: str | None, folder_name: str | None) -> list[FileData]:
            try:
                async with stack_ensure_aclosing() as folder_resources:
                    directory = await folder_resources.enter_async_context(
                        anyio.TemporaryDirectory(prefix="xpeech-feishu-folder-", dir=FEISHU_CACHE_DIR),
                    )
                    saved_file = await archive_message_folder(
                        self.channel, inbound_msg.message_id, file_key, folder_name, Path(directory),
                    )
                    resources.push_async_callback(folder_resources.pop_all().aclose)
                    return [FileData(file=saved_file)]
            except Exception:  # noqa: BLE001 - 单个文件夹失败时仍处理同一消息的其他内容。
                logger.exception("Failed to archive Feishu folder message_id={}", inbound_msg.message_id)
            try:
                result = await self.channel.send(
                    to=inbound_msg.chat_id,
                    message={"text": "读取飞书文件夹失败，请将文件夹压缩为 ZIP 后重新发送。"},
                    opts={"reply_to": inbound_msg.message_id},
                )
                ensure_send_success(result, operation="send folder failure notice")
            except Exception:  # noqa: BLE001 - 回复失败时仍处理同一消息的其他内容。
                logger.exception("Failed to notify Feishu folder failure message_id={}", inbound_msg.message_id)
            return []

        if inbound_msg.chat_type == "p2p":
            user_id, email = await self.get_user_identity(inbound_msg.sender_id)
            resource_dest_dir = FEISHU_CACHE_DIR / user_id
            session_metadata = {
                "open_id": inbound_msg.sender_id,
            }
            if email:
                session_metadata["email"] = email
            common_fields = {
                "message_id": inbound_msg.message_id,
                "chat_id": inbound_msg.chat_id,
                "user_id": user_id,
                "sender_name": inbound_msg.sender_name,
                "timestamp": timestamp,
                "session_metadata": session_metadata,
            }

            if isinstance(inbound_msg.content, MergeForwardContent):
                return Message(**common_fields, content=self._parse_forward(inbound_msg, inbound_msg.content))

            if isinstance(inbound_msg.content, TextContent):
                return Message(
                    **common_fields,
                    content=[TextData(text=inbound_msg.content.text)],
                )

            if isinstance(inbound_msg.content, ImageContent):
                saved_file = await _save_resource(
                    inbound_msg.message_id,
                    inbound_msg.content.image_key,
                    "image",
                    resource_dest_dir,
                )
                return Message(
                    **common_fields,
                    content=[FileData(file=saved_file)],
                )

            if isinstance(inbound_msg.content, (FileContent, MediaContent)):
                resource_type = "video" if isinstance(inbound_msg.content, MediaContent) else "file"
                saved_file = await _save_resource(
                    inbound_msg.message_id,
                    inbound_msg.content.file_key,
                    resource_type,
                    resource_dest_dir,
                    inbound_msg.content.file_name,
                )
                return Message(
                    **common_fields,
                    content=[FileData(file=saved_file)],
                )

            if isinstance(inbound_msg.content, FolderContent):
                return Message(
                    **common_fields,
                    content=await _save_folder(inbound_msg.content.file_key, inbound_msg.content.file_name),
                )

            if isinstance(inbound_msg.content, PostContent):
                parsed_content: list[TextData | FileData] = []
                text_buffer: list[str] = []
                post = inbound_msg.content.post
                post_blocks = post.get("content_v2") or []
                for item in chain.from_iterable(post_blocks):
                    tag = item["tag"]
                    if tag == "text":
                        text_buffer.append(item["text"])
                        continue
                    if tag == "a":
                        text_buffer.append(f"[{item['text']}]({item['href']})")
                        continue
                    if tag == "code_block":
                        code = item.get("text") or ""
                        language = item.get("language") or ""
                        # A longer fence keeps backticks in the original code intact.
                        longest = max((len(match) for match in re.findall(r"`+", code)), default=0)
                        fence = "`" * max(3, longest + 1)
                        language = re.sub(r"[^\w+.#-]", "", language)
                        separator = "" if code.endswith("\n") else "\n"
                        text_buffer.append(f"{fence}{language}\n{code}{separator}{fence}")
                        continue

                    if text_buffer:
                        parsed_content.append(TextData(text="\n".join(text_buffer)))
                        text_buffer = []
                    if tag == "img":
                        saved_file = await _save_resource(
                            inbound_msg.message_id,
                            item["image_key"],
                            "image",
                            resource_dest_dir,
                        )
                        parsed_content.extend(
                            (
                                TextData(text=f"[Attachment: {saved_file.name}]"),
                                FileData(file=saved_file),
                            )
                        )
                    else:
                        raise ValueError(f"Unknown tag: {tag}")

                if text_buffer:
                    parsed_content.append(TextData(text="\n".join(text_buffer)))

                post_files = post.get("files") or []
                for file_item in post_files:
                    file_key = file_item.get("file_key")
                    if file_item.get("is_folder") is True:
                        parsed_content.extend(await _save_folder(file_key, file_item.get("file_name")))
                        continue
                    if not file_key:
                        continue
                    saved_file = await _save_resource(
                        inbound_msg.message_id,
                        file_key,
                        "file",
                        resource_dest_dir,
                        file_item.get("file_name"),
                    )
                    parsed_content.append(FileData(file=saved_file))
                return Message(**common_fields, content=parsed_content)

        raise UnsupportedFeishuMessageError(
            f"Unsupported Feishu message: chat_type={inbound_msg.chat_type}, "
            f"content_type={type(inbound_msg.content).__name__}, "
            f"message_id={inbound_msg.message_id}"
        )

    def _parse_forward(self, inbound_msg: InboundMessage, content: MergeForwardContent) -> list[TextData]:
        if not content.loading and content.items:
            return [TextData(text=_render_forwarded_content(inbound_msg.message_id, content))]

        logger.error(
            "Feishu merged forward has no readable child messages message_id={}, error={}",
            inbound_msg.message_id,
            content.error,
        )
        return []
