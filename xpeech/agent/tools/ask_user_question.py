from ...utils.answer import QuestionForm
from .interactions import QuestionRequest


def ask_user_question(args: QuestionForm) -> QuestionRequest:
    """在任务执行过程中需要用户回答时，使用此工具提问并等待答复。非交互模式下不可用。

    - 收集用户的偏好或要求。
    - 澄清含义不明确的指令。
    - 请用户在实现方案之间作出决定。
    - 提供可行的后续方向，让用户选择如何继续。

    使用说明

    - 每次可提 1 到 4 道题，每题提供 2 到 4 个选项。
    - 每道题都有「其他补充」输入框，用户可直接填写自定义答案，也可为所选选项补充说明。
    - 题目默认单选。允许用户同时选择多个选项时，将 multiSelect 设为 true。
    - 有推荐选项时，将它放在首位，并在 label 末尾加上 " (Recommended)"。

    工具以 Markdown 有序列表返回答案，每项格式为「题号. 题目 → JSON 对象」。
    题号从 1 开始，跳过的题省略。choices 是所选选项名称的数组，supplement 是补充文字。

    示例

    ```json
    {
      "questions": [
        {
          "question": "这次用哪种方式导出报告？",
          "header": "导出方式",
          "options": [
            {"label": "导出 PDF (Recommended)", "description": "保留固定版式，方便直接分享"},
            {"label": "导出 Markdown", "description": "方便复制并继续编辑"}
          ]
        }
      ]
    }
    ```
    """
    return QuestionRequest(question=args)
