---
name: office
short_description: Office 文档与演示文稿处理
description: 制作、编辑和检查 Word 文档、PowerPoint 演示文稿及 Excel 工作簿，支持用预设版式生成可编辑的 PPTX、Office 格式转换、公式重算和 Office 或 PDF 页面预览。只需提取现有文件内容时可直接使用 read_doc_file。
always: true
license: MIT
---

# Office

**PPT 内容审查**：渲染出 PNG 后，选最需要核对的页面，用 `read_image` 逐张查看实际画面。**整次审查最多读取 3 张页面图片**，含复查。

先判断用户需要的是内容、可编辑文件，还是页面预览或格式转换。只读内容时用 `read_doc_file`。生成或修改文件时以用户提供的模板或最新版本为基础，保留原件并另存。旧版 `.doc`、`.ppt` 和 `.xls` 先转换为 `.docx`、`.pptx` 和 `.xlsx` 再编辑。

## 制作与编辑

- **Word** 用 `python-docx`。定点修改时保留 run，给 `paragraph.text` 赋值会丢掉 run 级格式。设置中日韩字体时同时填写 `run.font.name` 和 `w:eastAsia`。版面有变化时检查分页、表格及页眉页脚。
- **PowerPoint** 新建 PPT 且可采用预设版式时，优先用 `read_file` 查看 [PPT 模板生成指南](references/ppt-master/README.md)，用 JSON 填充版式，快速生成可编辑的 PPTX。需要自定义版式或编辑已有文件时，用 `python-pptx` 保留可编辑的文字、形状和常规图表，沿用源文件的尺寸和母版。新建时逐页渲染，修改时重点检查受影响的页面。通过 `read_image` 查看文字溢出、裁切和重叠，发现问题后修正，并在读图额度内复查。
- **Excel** 用 `openpyxl` 修改目标单元格，保留其他工作表、格式和公式。需要交付公式结果时用 Calc 重算，再以 `data_only=True` 回读关键值，同时确认公式仍保留。检查汇总范围和关键结果中的公式错误。

优先复用工作区已有的 Python 环境。缺少依赖时按需使用 `uv run --with <包名> python ...`。需要查看 PDF 页面的实际版面时用 `render`，需要按页读取 PDF 文本时可用 `pypdf`。

## PowerPoint 页面内容审查

1. 用 `shell` 渲染 `.pptx`。省略 `--pages` 会渲染整份演示文稿，也可以用 `--pages` 选单页或连续页码。将 `$SKILL_DIR` 设为 `read_skill` 返回的绝对目录，将 `deck.pptx` 换成实际文件路径。

   ```bash
   uv run python "$SKILL_DIR/scripts/office.py" render "deck.pptx" --out-dir /tmp/office-review
   ```

2. 从脚本列出的 PNG 中选最多 3 张，优先选本次修改的页面、核心结论页或包含关键数据的页面。每张调用一次 `read_image`，把对应的图片路径填入 `path`。
3. 对照用户要求和源材料，核对画面中的标题、正文、数据、单位和图表标签，同时检查文字溢出、裁切和重叠。发现问题就修正并保存。复查时用 `read_image` 打开的图片也计入同一次审查的 3 张上限。需要核对其他页的文字时，用 `python-pptx` 按页读取。

## Shell 工具

`scripts/office.py` 提供 `render`、`convert`、`recalculate` 和 `edit`。需要使用时，用 `read_file` 打开技能目录下的 [命令参考](references/commands.md)，查找对应操作和参数。`read_skill` 返回技能目录的绝对路径，每次 Shell 调用可直接使用该路径。

渲染较长的 Word、Excel 或 PDF 文件时分批选页，用 `read_image` 检查脚本列出的 PNG。遇到字体缺失提示时，结合实际显示判断是否需要调整。交付前重开最终文件，确认目标修改和输出格式，再用 `send_file` 发送用户所需的文件。
