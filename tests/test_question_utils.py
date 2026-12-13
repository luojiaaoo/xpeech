import json

import pytest

from xpeech.agent.tools.ask_user_question import ask_user_question
from xpeech.agent.tools.helper import as_tool
from xpeech.utils.answer import ExecutionConfirmation, QuestionForm


CHOICE = {
    "question": "选什么？",
    "header": "水果",
    "options": [{"label": "苹果", "description": "红色"}, {"label": "香蕉", "description": "黄色"}],
}
CONFIRMATION = {
    "title": "执行确认",
    "description": "是否继续？\n请确认执行参数。",
    "tool_call_id": "call-1",
    "tool_name": "ping",
    "arguments": {},
    "timeout_seconds": 300,
}


@pytest.mark.parametrize("serialized", [False, True])
def test_execution_confirmation_has_no_form_fields(serialized):
    prompt = (ExecutionConfirmation.model_validate_json(json.dumps(CONFIRMATION)) if serialized
              else ExecutionConfirmation.model_validate(CONFIRMATION))
    assert prompt.model_dump() == CONFIRMATION


@pytest.mark.parametrize("field", list(CONFIRMATION))
def test_execution_confirmation_requires_all_fields(field):
    incomplete = CONFIRMATION.copy()
    del incomplete[field]
    with pytest.raises(ValueError, match="Field required"):
        ExecutionConfirmation.model_validate(incomplete)
    with pytest.raises(ValueError):
        ExecutionConfirmation.model_validate({**CONFIRMATION, field: None})


@pytest.mark.parametrize("extra", [{"type": "confirm"}, {"fields": []}, {"submit_label": "执行"}, {"subtitle": "旧副标题"}, {"confirm_label": "运行"}, {"view_label": "输出"}])
def test_execution_confirmation_rejects_extra_fields(extra):
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ExecutionConfirmation.model_validate({**CONFIRMATION, **extra})


def test_ask_user_question_exposes_structured_form_schema():
    parameters = as_tool(ask_user_question)["function"]["parameters"]
    assert parameters["type"] == "object"
    assert set(parameters["properties"]) == {"questions"}
    questions = parameters["properties"]["questions"]
    assert questions["type"] == "array"
    assert (questions["minItems"], questions["maxItems"]) == (1, 4)
    choice = parameters["$defs"]["ChoiceQuestion"]["properties"]
    assert set(choice) == {"question", "header", "options", "multi_select"}
    assert choice["header"]["maxLength"] == 12
    assert (choice["options"]["minItems"], choice["options"]["maxItems"]) == (2, 4)
    assert set(parameters["$defs"]["QuestionOption"]["properties"]) == {"label", "description"}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"header": "a" * 13}, "at most 12 characters"),
        ({"options": [{"label": "A", "description": "First"}]}, "at least 2 items"),
        ({"options": [{"label": "A", "description": "First"}] * 2}, "选项名称必须唯一"),
        ({"options": [{"label": " A", "description": "First"}] * 2}, "不能有首尾空白"),
    ],
)
def test_question_form_rejects_invalid_choices(change, error):
    with pytest.raises(ValueError, match=error):
        QuestionForm.model_validate({"questions": [{"question": "Which?", "header": "Choice", **change}]})


@pytest.mark.parametrize("serialized", [False, True])
def test_validators_reject_the_other_question_type(serialized):
    form = {"questions": [CHOICE]}
    confirmation = {"description": "请确认"}
    with pytest.raises(ValueError, match="Field required"):
        if serialized:
            QuestionForm.model_validate_json(json.dumps(confirmation))
        else:
            QuestionForm.model_validate(confirmation)
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        if serialized:
            ExecutionConfirmation.model_validate_json(json.dumps(form))
        else:
            ExecutionConfirmation.model_validate(form)


def test_confirmation_validator_reports_invalid_json():
    with pytest.raises(ValueError, match="Invalid JSON"):
        ExecutionConfirmation.model_validate_json("{")


def test_question_form_rejects_camel_case_multi_select():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        QuestionForm.model_validate({"questions": [{**CHOICE, "multiSelect": True}]})


def test_question_form_rejects_old_field_format():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        QuestionForm.model_validate({"questions": [{"type": "input", "name": "answer", "label": "回答"}]})


@pytest.mark.parametrize("extra", [{"type": "form"}, {"fields": [CHOICE]}])
def test_question_form_rejects_old_properties(extra):
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        QuestionForm.model_validate({"questions": [CHOICE], **extra})
