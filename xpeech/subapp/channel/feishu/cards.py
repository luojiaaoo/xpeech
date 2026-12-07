from __future__ import annotations

import json
from typing import Any

from ....agent.tools.execution_request import EXECUTION_PARAMETERS
from ....utils.answer import ChoiceQuestion, ExecutionConfirmation, QuestionForm
from .formatting import collapsible_header, ensure_markdown, plain_text


def build_feishu_tool_details(call: dict[str, Any]) -> dict[str, Any]:
    """把函数名和实际参数收进默认折叠的详情，排除展示文案字段。"""
    arguments = call["arguments"]
    if isinstance(arguments, dict):
        arguments = {key: value for key, value in arguments.items() if key not in EXECUTION_PARAMETERS}
    text = json.dumps(arguments, ensure_ascii=False, indent=2)
    details = f'**{call["name"]}**\n```json\n{text}\n```'
    return {
        "tag": "collapsible_panel",
        "expanded": False,
        "header": collapsible_header("工具与参数"),
        "elements": [{"tag": "markdown", "content": ensure_markdown(details, 6000)}],
    }


def build_feishu_background_task_card(
    content: str,
    schedule_type: str,
    schedule_value: str,
) -> dict[str, Any]:
    """Build a Feishu card for a background Agent task result."""
    return {
        "schema": "2.0",
        "header": {
            "title": plain_text("定时任务执行结果"),
            "template": "blue",
            "padding": "12px 12px 12px 12px",
        },
        "body": {
            "elements": [
                {
                    "tag": "markdown",
                    "content": ensure_markdown(
                        f"**调度类型**：{schedule_type}\n"
                        f"**调度表达式**：`{schedule_value}`"
                    ),
                    "text_align": "left",
                    "text_size": "normal",
                    "margin": "0px 0px 0px 0px",
                },
                {
                    "tag": "markdown",
                    "content": ensure_markdown(content),
                    "text_align": "left",
                    "text_size": "normal",
                    "margin": "0px 0px 0px 0px",
                },
            ]
        },
    }


def build_feishu_quick_schedule_card(timezone_name: str, *, confirmation: str = "") -> dict[str, Any]:
    if confirmation:
        elements = [{"tag": "div", "text": plain_text(confirmation)}]
    else:
        elements = [{
            "tag": "form",
            "name": "quick_schedule",
            "elements": [
                {
                    "tag": "picker_time",
                    "name": "daily_time",
                    "placeholder": plain_text(f"每天几点（{timezone_name}）"),
                    "required": True,
                },
                {
                    "tag": "input",
                    "name": "prompt",
                    "input_type": "multiline_text",
                    "placeholder": plain_text("请输入到时要发送的提示词"),
                    "width": "fill",
                    "required": True,
                },
                {
                    "tag": "button",
                    "name": "submit_schedule",
                    "text": plain_text("创建任务"),
                    "type": "primary_filled",
                    "form_action_type": "submit",
                },
            ],
        }]
    return {
        "schema": "2.0",
        "config": {"update_multi": True, "enable_forward": False},
        "header": {
            "title": plain_text("定时任务已创建" if confirmation else "快速定时任务"),
            "template": "green" if confirmation else "blue",
        },
        "body": {"elements": elements},
    }


def _feishu_choice(question: ChoiceQuestion, index: int, *, disabled: bool, value: Any) -> dict[str, Any]:
    component = {
        "tag": "multi_select_static" if question.multi_select else "select_static",
        "placeholder": plain_text("请选择"),
        "options": [
            {"text": plain_text(option.label), "value": f"option{index}_{option_index}"}
            for option_index, option in enumerate(question.options, start=1)
        ],
        "type": "default",
        "width": "default",
        "required": False,
        "name": f"question_{index}",
        "disabled": disabled,
    }
    if question.multi_select and isinstance(value, list):
        component["selected_values"] = value
    elif not question.multi_select and isinstance(value, str) and value:
        component["initial_option"] = value
    return component


def build_feishu_interaction_card(
    context: str, *, tool_result: dict[str, Any] | None = None, disabled: bool = False,
    answers: dict[str, Any] | None = None, confirmation: bool = False,
) -> dict[str, Any]:
    if confirmation:
        prompt = ExecutionConfirmation.model_validate_json(context)
        return _build_feishu_confirm_card(prompt, tool_result, disabled=disabled)
    form = QuestionForm.model_validate_json(context)
    return _build_feishu_form_card(form, disabled=disabled, answers=answers)


def _build_feishu_confirm_card(
    prompt: ExecutionConfirmation, tool_result: dict[str, Any] | None, *, disabled: bool = False,
) -> dict[str, Any]:
    elements: list[dict[str, Any]] = []
    description = prompt.description
    if description:
        elements.append(
            {
                "tag": "div",
                "text": {
                    "tag": "plain_text",
                    "content": description,
                    "text_size": "normal",
                    "text_align": "left",
                    "text_color": "default",
                },
                "margin": "0px 0px 0px 0px",
            }
        )

    if prompt.tool_name:
        elements.append(build_feishu_tool_details({
            "name": prompt.tool_name, "arguments": prompt.arguments,
        }))
    if not disabled and tool_result is None:
        elements.append({
            "tag": "markdown", "text_size": "notation",
            "content": f"请在 {prompt.timeout_seconds} 秒内确认；取消或超时均不会执行。",
        })

    success = tool_result["success"] if tool_result is not None else None
    if tool_result is not None:
        value = tool_result["result"]
        result_text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
        elements.append({
            "tag": "markdown",
            "content": ensure_markdown("执行失败" if success is False else "执行完成"),
        })
        elements.append({
            "tag": "collapsible_panel", "expanded": False,
            "header": collapsible_header("结果"),
            "elements": [{"tag": "markdown", "content": ensure_markdown(result_text, 6000)}],
        })
    buttons = [
        {
            "tag": "button",
            "text": plain_text(label),
            "type": "primary" if decision == "confirm" else "default",
            "width": "default",
            "disabled": disabled or tool_result is not None,
            "behaviors": [{"type": "callback", "value": {
                "decision": decision,
                "tool_call_id": prompt.tool_call_id,
            }}],
        }
        for label, decision in (("确认", "confirm"), ("取消", "cancel"))
    ]
    elements.append(_feishu_confirmation_actions(buttons))

    return _feishu_confirmation_card(prompt.title, "", elements, success=success)


def _build_feishu_form_card(
    form: QuestionForm, *, disabled: bool = False, answers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    answers = answers or {}
    elements: list[dict[str, Any]] = []
    for index, question in enumerate(form.questions, start=1):
        if index > 1:
            elements.append({"tag": "hr"})
        name = f"question_{index}"
        elements.append({
            "tag": "markdown",
            "content": ensure_markdown(f"【{question.header}】{question.question}"),
        })
        elements.append(_feishu_choice(question, index, disabled=disabled, value=answers.get(name)))
        supplement_name = f"{name}_supplement"
        elements.append({
            "tag": "input",
            "placeholder": plain_text("其他补充..."),
            "default_value": answers.get(supplement_name) or "",
            "width": "default",
            "required": False,
            "name": supplement_name,
            "disabled": disabled,
        })
    submit = {
        "tag": "button",
        "text": plain_text("提交"),
        "type": "primary_filled",
        "width": "default",
        "disabled": disabled,
        "form_action_type": "submit",
        "name": "submit_btn",
        "margin": "4px 0px 4px 0px",
    }
    elements.append({
        "tag": "column_set",
        "flex_mode": "flow",
        "horizontal_spacing": "8px",
        "horizontal_align": "left",
        "columns": [{
            "tag": "column",
            "width": "auto",
            "elements": [submit],
            "vertical_spacing": "8px",
            "horizontal_align": "left",
            "vertical_align": "top",
        }],
    })
    return {
        "schema": "2.0",
        "config": {"update_multi": True},
        "body": {
            "direction": "vertical",
            "elements": [{
                "tag": "form",
                "elements": elements,
                "direction": "vertical",
                "vertical_spacing": "12px",
                "horizontal_align": "left",
                "vertical_align": "top",
                "padding": "8px 8px 8px 8px",
                "margin": "0px 0px 0px 0px",
                "name": "question_form",
            }],
        },
    }


def _feishu_confirmation_actions(buttons: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "tag": "column_set",
        "horizontal_align": "left",
        "columns": [
            {
                "tag": "column",
                "width": "auto",
                "elements": [button],
                "vertical_align": "top",
            }
            for button in buttons
        ],
    }


def _feishu_confirmation_card(
    title: str, subtitle: str, elements: list[dict[str, Any]], *, success: bool | None = None,
) -> dict[str, Any]:
    return {
        "schema": "2.0",
        "config": {
            "update_multi": True,
            "style": {
                "text_size": {
                    "normal_v2": {
                        "default": "normal",
                        "pc": "normal",
                        "mobile": "heading",
                    }
                }
            },
        },
        "body": {
            "direction": "vertical",
            "padding": "12px 12px 12px 12px",
            "elements": elements,
        },
        "header": {
            "title": plain_text(title),
            "subtitle": plain_text(subtitle),
            "template": "green" if success is True else "red" if success is False else "blue",
            "padding": "12px 12px 12px 12px",
        },
    }
