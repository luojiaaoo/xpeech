---
name: office
description: 制作、编辑和检查 Word 文档、PowerPoint 演示文稿及 Excel 工作簿，支持 Office 格式转换、公式重算和 Office 或 PDF 页面预览。只需提取现有文件内容时可直接使用 read_doc_file。
always: true
license: MIT
---

# Office

先判断用户需要的是内容、可编辑文件，还是页面预览或格式转换。只读内容时用 `read_doc_file`。生成或修改文件时以用户提供的模板或最新版本为基础，保留原件并另存。旧版 `.doc`、`.ppt` 和 `.xls` 先转换为 `.docx`、`.pptx` 和 `.xlsx` 再编辑。

## 制作与编辑

- **Word** 用 `python-docx`。定点修改时保留 run，给 `paragraph.text` 赋值会丢掉 run 级格式。设置中日韩字体时同时填写 `run.font.name` 和 `w:eastAsia`。版面有变化时检查分页、表格及页眉页脚。
- **PowerPoint** 用 `python-pptx` 保留可编辑的文字、形状和常规图表。沿用源文件的尺寸和母版。新建时逐页渲染，修改时重点检查受影响的页面。通过 `read_image` 查看文字溢出、裁切和重叠，修正后复查。
- **Excel** 用 `openpyxl` 修改目标单元格，保留其他工作表、格式和公式。需要交付公式结果时用 Calc 重算，再以 `data_only=True` 回读关键值，同时确认公式仍保留。检查汇总范围和关键结果中的公式错误。

优先复用工作区已有的 Python 环境。缺少依赖时按需使用 `uv run --with <包名> python ...`。需要查看 PDF 页面的实际版面时用 `render`，需要按页读取 PDF 文本时可用 `pypdf`。

## Shell 工具

`scripts/office.py` 提供 `render`、`convert`、`recalculate` 和 `edit`。需要使用时，用 `read_file` 打开技能目录下的 [命令参考](references/commands.md)，查找对应操作和参数。`read_skill` 返回技能目录的绝对路径，每次 Shell 调用可直接使用该路径。

渲染较长的文件时分批选页，用 `read_image` 检查脚本列出的 PNG。遇到字体缺失提示时，结合实际显示判断是否需要调整。交付前重开最终文件，确认目标修改和输出格式，再用 `send_file` 发送用户所需的文件。
