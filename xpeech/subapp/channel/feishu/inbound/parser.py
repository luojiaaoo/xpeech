from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import replace
from itertools import chain
from pathlib import Path
from typing import Any

import anyio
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
from lark_channel.channel.normalize.mentions import extract_mentions, resolve_mentions
from loguru import logger

from .....utils.helper import stack_ensure_aclosing
from ...schema import FileData, Message, TextData
from ..channel import XpeechFeishuChannel
from ..config import FEISHU_CACHE_DIR
from ..delivery import ensure_send_success
from ..folder import archive_message_folder


class UnsupportedFeishuMessageError(ValueError):
    """表示当前适配器不支持该飞书消息。"""


def _render_forwarded_content(message_id: str, content: MergeForwardContent) -> str:
    """展开合并转发的正文，并附上供按需下载的附件引用。"""

    def normalize_forwarded_content(forward: MergeForwardContent) -> MergeForwardContent:
        items = []
        for item in forward.items:
            child = item.content
            if isinstance(child, MergeForwardContent):
                child = normalize_forwarded_content(child)
            elif isinstance(child, TextContent):
                # Feishu numbers @ placeholders independently in each child message.
                mentions = extract_mentions(item.raw.get("mentions"))
                child = replace(child, text=resolve_mentions(child.text, mentions))
            elif isinstance(child, PostContent) and "content_v2" in child.post and "content" not in child.post:
                # The SDK recognizes a top-level post document by its content key.
                child = replace(child, post={**child.post, "content": child.post["content_v2"]})
            items.append(replace(item, content=child))
        return replace(forward, items=items)

    text, attachments = flatten_content(normalize_forwarded_content(content))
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


async def parse_message(
    inbound_msg: InboundMessage,
    resources: AsyncExitStack,
    *,
    channel: XpeechFeishuChannel,
    get_user_identity: Callable[[str], Awaitable[tuple[str, str | None]]],
) -> Message:
    """解析飞书私聊消息，引用附件和文件夹归档由调用方的资源栈清理。"""

    async def parse_quote(parent_id: str) -> list[TextData | FileData]:
        # The SDK requests user_card_content, which includes the full CardKit body.
        unavailable = TextData(text="引用的飞书消息无法读取。")
        try:
            quote = await channel.fetch_quoted_context(parent_id)
            # 只把当前会话中仍可读取的原消息拼进回复。
            if (
                quote is None
                or quote.message_id != parent_id
                or quote.raw.get("chat_id") != inbound_msg.chat_id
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
                forward = await channel.fetch_merge_forward(parent_id)
                if not forward.items:
                    return [unavailable]
                quoted_text = _render_forwarded_content(parent_id, forward)
                # 合并转发的附件引用已经写入正文，由读取方按需下载。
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
                saved_file = await channel.download_resource_to_file(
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

    async def parse_current_content(user_id: str) -> list[TextData | FileData]:
        resource_dest_dir = FEISHU_CACHE_DIR / "feishu-attachments" / user_id

        async def save_resource(
            file_key: str,
            resource_type: str,
            file_name: str | None = None,
        ) -> Path:
            kwargs: dict[str, Any] = {
                "resource_type": resource_type,
                "message_id": inbound_msg.message_id,
                "dest_dir": resource_dest_dir,
            }
            if file_name:
                kwargs["file_name"] = file_name
            return await channel.download_resource_to_file(file_key, **kwargs)

        async def save_folder(file_key: str | None, folder_name: str | None) -> list[TextData | FileData]:
            try:
                async with stack_ensure_aclosing() as folder_resources:
                    directory = await folder_resources.enter_async_context(
                        anyio.TemporaryDirectory(prefix="xpeech-feishu-folder-", dir=FEISHU_CACHE_DIR),
                    )
                    saved_file = await archive_message_folder(
                        channel, inbound_msg.message_id, file_key, folder_name, Path(directory),
                    )
                    # 归档成功后移交清理回调，让调用方在发送 ZIP 后再清理临时目录。
                    resources.push_async_callback(folder_resources.pop_all().aclose)
                    return [FileData(file=saved_file)]
            except Exception:  # noqa: BLE001 - 单个文件夹失败时仍处理同一消息的其他内容。
                logger.exception("Failed to archive Feishu folder message_id={}", inbound_msg.message_id)
            try:
                result = await channel.send(
                    to=inbound_msg.chat_id,
                    message={"text": "读取飞书文件夹失败，请将文件夹压缩为 ZIP 后重新发送。"},
                    opts={"reply_to": inbound_msg.message_id},
                )
                ensure_send_success(result, operation="send folder failure notice")
            except Exception:  # noqa: BLE001 - 回复失败时仍处理同一消息的其他内容。
                logger.exception("Failed to notify Feishu folder failure message_id={}", inbound_msg.message_id)
            return []

        async def parse_post(content: PostContent) -> list[TextData | FileData]:
            """按原顺序输出富文本和内嵌图片，最后追加 files 中的附件。"""
            parsed_content: list[TextData | FileData] = []
            text_buffer: list[str] = []
            post = content.post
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
                    saved_file = await save_resource(item["image_key"], "image")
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
                    parsed_content.extend(await save_folder(file_key, file_item.get("file_name")))
                    continue
                if not file_key:
                    continue
                saved_file = await save_resource(file_key, "file", file_item.get("file_name"))
                parsed_content.append(FileData(file=saved_file))
            return parsed_content

        content = inbound_msg.content
        if isinstance(content, MergeForwardContent):
            if not content.loading and content.items:
                return [TextData(text=_render_forwarded_content(inbound_msg.message_id, content))]
            logger.error(
                "Feishu merged forward has no readable child messages message_id={}, error={}",
                inbound_msg.message_id,
                content.error,
            )
            return []
        if isinstance(content, TextContent):
            return [TextData(text=content.text)]
        if isinstance(content, ImageContent):
            return [FileData(file=await save_resource(content.image_key, "image"))]
        if isinstance(content, (FileContent, MediaContent)):
            resource_type = "video" if isinstance(content, MediaContent) else "file"
            return [FileData(file=await save_resource(content.file_key, resource_type, content.file_name))]
        if isinstance(content, FolderContent):
            return await save_folder(content.file_key, content.file_name)
        if isinstance(content, PostContent):
            return await parse_post(content)
        raise unsupported_message()

    def unsupported_message() -> UnsupportedFeishuMessageError:
        return UnsupportedFeishuMessageError(
            f"Unsupported Feishu message: chat_type={inbound_msg.chat_type}, "
            f"content_type={type(inbound_msg.content).__name__}, "
            f"message_id={inbound_msg.message_id}"
        )

    if inbound_msg.chat_type != "p2p":
        raise unsupported_message()

    timestamp = inbound_msg.create_time // 1000
    user_id, email = await get_user_identity(inbound_msg.sender_id)
    session_metadata = {"open_id": inbound_msg.sender_id}
    if email:
        session_metadata["email"] = email
    message = Message(
        message_id=inbound_msg.message_id,
        chat_id=inbound_msg.chat_id,
        user_id=user_id,
        sender_name=inbound_msg.sender_name,
        timestamp=timestamp,
        session_metadata=session_metadata,
        content=await parse_current_content(user_id),
    )
    # The SDK omits reply when parent_id equals root_id, including direct replies in private chats.
    parent_id = inbound_msg.reply.message_id if inbound_msg.reply else inbound_msg.raw.get("parent_id")
    if not parent_id or parent_id == inbound_msg.message_id or not message.content:
        return message
    # 保持斜杠命令为单条文本，供下游识别。
    if (
        len(message.content) == 1
        and isinstance(message.content[0], TextData)
        and message.content[0].text.lstrip().startswith("/")
    ):
        return message

    # 给开头的空切片赋值，将引用内容原地插到回复正文之前。
    message.content[:0] = await parse_quote(parent_id)
    return message
