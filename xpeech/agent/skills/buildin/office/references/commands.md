# Office Shell 命令

示例中的 `$SKILL_DIR` 是 `read_skill` 返回的技能目录。每次调用 `shell` 时重新设置该变量，或直接写脚本的绝对路径。用引号包住含空格的路径和工作表名。转换、重算和编辑都需要新的输出文件名。子命令接受 `--help`。

## 页面预览

```bash
uv run python "$SKILL_DIR/scripts/office.py" render deck.pptx --pages 2-5
uv run python "$SKILL_DIR/scripts/office.py" render report.pdf --pages 1 --out-dir /tmp/office-review
uv run --with 'openpyxl>=3.1.5,<4' python "$SKILL_DIR/scripts/office.py" render budget.xlsx --sheet '汇总' --range A1:D20
```

`--pages` 使用从 1 开始的页码或闭区间。页码以导出的 PDF 为准，工作表可能分页，隐藏幻灯片可能被跳过。省略 `--pages` 会选中全部页面。页数未知时可先只加 `--max-pages`，例如用 `--max-pages 8` 预览 PDF。选页超过上限时，命令会在生成 PNG 前中止，并在错误信息中报告 PDF 的总页数，随后可用 `--pages` 选页。`--range` 要和 `--sheet` 一起使用。

审查 PowerPoint 页面时，从生成的 PNG 中用 `read_image` 逐张查看，整次审查合计最多读取 3 张，包含复查时读的图片。

Office 文件先由 LibreOffice 生成临时 PDF，再由 Poppler 输出 PNG。PNG 写入 `--out-dir` 下本次独立的子目录，默认父目录为工作区的 `office-review`。用 `read_image` 打开命令返回的图片路径。需要程序化读取结果时使用 `--json`。

## 格式转换与公式重算

```bash
uv run python "$SKILL_DIR/scripts/office.py" convert original.ppt editable.pptx
uv run python "$SKILL_DIR/scripts/office.py" convert report.docx report.pdf
uv run python "$SKILL_DIR/scripts/office.py" convert report.docx report.txt
uv run python "$SKILL_DIR/scripts/office.py" convert budget.xlsx summary.csv --sheet '汇总'
uv run python "$SKILL_DIR/scripts/office.py" recalculate draft.xlsx final.xlsx
```

`convert` 根据输出扩展名选择格式。Word 类文件可导出 DOCX、ODT、PDF 或 UTF-8 TXT，演示文稿可导出 PPTX、ODP 或 PDF，工作簿可导出 XLSX、ODS、PDF 或 UTF-8 CSV。多工作表导出 CSV 时须指定 `--sheet`，导出后检查表头、代表性数据和记录数。

`recalculate` 接受 XLS、XLSX 或 ODS，输出 XLSX 或 ODS。重算后在最终文件上验证所需结果。再次用 openpyxl 保存 XLSX 会丢掉公式结果缓存，仍需交付缓存时应在最后一次保存后重算。

## 定点编辑

将本轮修改存成工作区内的 UTF-8 JSON 数组，例如 `changes.json`。同一个数组内的修改按顺序执行，全部成功后才写出结果。

```bash
uv run --with 'openpyxl>=3.1.5,<4' python "$SKILL_DIR/scripts/office.py" edit budget.xlsx revised.xlsx --changes-file changes.json
uv run --with 'python-docx>=1.2,<2' python "$SKILL_DIR/scripts/office.py" edit report.docx revised.docx --changes-file changes.json
uv run --with 'python-pptx>=1.0.2,<2' python "$SKILL_DIR/scripts/office.py" edit deck.pptx revised.pptx --changes-file changes.json
```

Excel 用 `set_cell`，可设置文本、数值、布尔值和公式。用 `null` 清空单元格。

```json
[
  {"kind": "set_cell", "sheet": "汇总", "cell": "B3", "value": "=SUM(B1:B2)"}
]
```

Word 和 PowerPoint 用 `replace_text`。默认要求恰好匹配一次，需要修改所有匹配处时加 `"replace_all": true`。PowerPoint 可加从 1 开始的 `slide` 限定幻灯片。匹配区分大小写，允许跨相邻的纯文本 run。替换文字沿用命中起点的字符样式。跨段落、软换行、字段或不同样式需要分别保留的替换，以及 Word 页眉页脚，按对应文档结构编辑。

```json
[
  {"kind": "replace_text", "old_text": "2025 年度总结", "new_text": "2026 年度总结", "slide": 2}
]
```

Word 使用此示例时去掉 `slide`。出现零匹配时，核对源文件中的文字、页码和内容位置，再调整匹配范围。
