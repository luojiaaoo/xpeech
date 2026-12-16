from pathlib import Path
from textwrap import dedent

from ...agent.server.schema import InboundMessage, InputText
from ...utils._model_messages import CONTEXT_SCOPE, ReminderScope


def wrap_prompt_section(tag: str, content: str) -> str:
    content = content.strip()
    return f"<{tag}>\n{content}\n</{tag}>" if content else ""


def build_system_reminder(content: str, *, scope: ReminderScope) -> dict[str, str]:
    """生成带保留范围的运行时提醒。"""
    return {
        "role": "user",
        "content": wrap_prompt_section("system-reminder", content),
        CONTEXT_SCOPE: scope.value,
    }


def build_inbound_message_metadata(*metas: dict[str, str], sort: bool = False) -> str:
    """将 dict[str,str] 元属性转为适合 AI 阅读的字符串。

    Args:
        meta: 元属性字典，例如 {"author": "tom", "mime": "text/plain"}
        tag: 外层包裹标签，传空字符串 "" 则不包裹
        sort: 是否按键名排序（让输出更稳定，便于 AI 阅读）

    Returns:
        格式化后的字符串

    Examples:
        >>> build({"author": "tom", "size": "1KB"})
        'author: tom\nsize: 1KB'
    """
    if not metas:
        body = ""
    else:
        meta = {k: v for d in metas for k, v in d.items()}
        # 排序可保证输出稳定，避免字典无序导致 Prompt 抖动
        items = sorted(meta.items()) if sort else meta.items()
        # 将值中的换行转义，防止破坏整体格式
        lines = [f"{k}: {v.replace(chr(10), '\\n')}" for k, v in items]
        body = "\n".join(lines)
    return body


async def build_user_prompt(message: InboundMessage, workspace: Path):

    # 时间和元数据
    parts = [
        {
            "type": "text",
            "text": build_inbound_message_metadata(
                message.session_metadata,
                {
                    "user_id": message.user_id,
                    "session_id": message.session_id,
                    "channel": message.channel,
                },
                {"sender_name": message.sender_name},
                {"timestamp": message.timestamp.strftime("%Y-%m-%d %H:%M (%A)")},
            ),
        }
    ]

    files: list[Path] = []

    for input in message.content:
        if isinstance(input, InputText):
            parts.append({"type": "text", "text": input.text})
    files.extend(message.files)
    # 文件提示词
    file_paths: str = ""
    for file in files:
        file_paths += f"- {file.relative_to(workspace).as_posix()}"
    if file_paths:
        parts.append(
            {
                "type": "text",
                "text": dedent(
                    f"""
                        ## Attachments
                        The user has uploaded {len(files)} file(s). You may reference them:

                    """
                ).lstrip()
                + file_paths,
            }
        )
    return {
        "role": "user",
        "timestamp": message.timestamp.timestamp(),
        "content": parts,
    }
