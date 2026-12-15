# PPT Master 模板生成

将模型整理的内容写入 JSON，再由 `python-pptx` 填入脚本内置的固定版式，生成 16:9 可编辑 PPTX。适合接受预设版式的汇报、培训课件和产品介绍。

## 运行方式

将 `$SKILL_DIR` 设为 `read_skill` 返回的 `office` 技能目录。命令从用户工作区执行，JSON 和 PPTX 都保存在工作区。

1. 根据用户提供的主题、受众和材料整理内容。用户已给出配色或大纲时直接沿用。
2. 参考 [配置示例](example-config.json) 和 [暖色配置示例](example-config-warm.json)，写出工作区内的 JSON。必需字段为 `meta` 和非空 `slides`。
3. 运行生成命令，回读 PPTX 核对页数、主要文字和图表数据，再按 [Office 页面审查流程](../../SKILL.md#powerpoint-页面内容审查) 查看实际画面。整次审查最多用 `read_image` 读取 3 张页面图片，含复查。确认后用 `send_file` 交付。

```bash
uv run --with-requirements "$SKILL_DIR/references/ppt-master/requirements.txt" \
  python "$SKILL_DIR/scripts/generate_ppt.py" --config ./ppt_config.json --output ./report.pptx
```

## 可用配置与边界

- `slides[].type` 支持 `cover`、`toc`、`section`、`content`、`chart`、`table`、`image`、`flowchart`、`ending`。正文 `content` 是含 `text`、可选 `level`/`bold`/`font_size` 的对象数组。
- `meta.category` 选择脚本内置的类别配色；`style.color_primary`、`color_secondary`、`color_accent`、`color_background`、`color_text` 覆盖颜色，`font_title`、`font_body` 和 `palette` 覆盖字体与图表配色。
- 图表 `categories` 与各 `series[].values` 数量必须相等。散点图的 `categories` 是数值 X 坐标。见 [图表参考](chart-guide.md)，可用类型以 [生成脚本](../../scripts/generate_ppt.py) 的 `CHART_TYPE_MAP` 为准。
- 图片通过本地 `image_path` 插入，缺失时显示占位框。流程图使用横向节点和箭头。字体由查看文档的机器提供，较长的正文可拆成多页。
