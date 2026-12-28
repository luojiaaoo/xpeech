# 飞书渠道

入口是 `app.run(chat_url, host, port)`，同一进程提供内部任务管理 API 和飞书长连接。`FeishuBridge` 负责组装组件、注册 SDK 回调、控制消息合批和连接生命周期，业务组件通过构造参数显式传递依赖，不再通过多重继承共享状态。

| 模块 | 职责 |
| --- | --- |
| `app.py` | 内部任务 API、健康检查、飞书连接和调度器生命周期 |
| `bridge.py` | 组件组装、合批入口、`/stop` 指令和飞书连接生命周期 |
| `channel.py` | 飞书 SDK 兼容处理、卡片元素局部更新 |
| `inbound/` | 入站组件入口、发送者身份查询与缓存 |
| `inbound/parser.py` | 独立消息解析、引用展开、附件下载 |
| `conversation.py` | 消费后端聊天事件，分发文本、文件、工具和问题事件，处理后端错误 |
| `delivery.py` | 普通消息、流式输出、会话进度卡片发送，校验发送结果 |
| `progress.py` | 按配置管理思考和工具进度的详细或简要展示 |
| `tools.py` | 工具调用卡片的创建、按调用 ID 更新、结果着色和流式收尾 |
| `questions.py` | 问题卡片发送、回调提交、重复点击保护 |
| `schedule.py` | PostgreSQL 任务持久化、到期调用 `/chat_sync`、直接发送结果 |
| `jobstore.py` | 写入可直接查询的任务详情，启动时回填已有任务 |
| `formatting.py` | 聊天事件展示规则、Markdown 转义、内容截断 |
| `cards.py` | 表单、执行确认和定时任务结果的纯卡片构建函数 |
| `config.py` | 渠道常量 |

消息路径：SDK → `bridge` → `inbound` → `conversation` → `delivery` / `tools` / `questions`。卡片回调直接交给 `questions`，后台任务独立走 `schedule`。

私聊发送独立文本 `/stop`（允许首尾空白）会立即用当前用户的 JWT 和默认会话 ID 调用 `POST /chat/stop`。
飞书用命令卡片显示停止结果，已排队的普通消息仍按原顺序处理。

状态归属：

- `delivery.session_update_message_id` 保存用户当前可覆盖的进度消息，由入站批次结束时清理。
- `questions.question_cards` 保存等待提交的问题卡片。每张卡片独立加锁，避免重复提交。执行确认沿用原有说明正文与确认 / 取消按钮。
- `conversation.consume()` 的局部变量保存当前请求的工具卡片和问题关联。请求结束或取消时，清理问题索引并结束工具卡片流。

修改卡片样式优先看 `formatting.py` 和 `cards.py`；新增聊天事件从 `conversation.py` 分发到对应组件。后台任务不经过聊天消费流程。

相关回归测试：`tests/test_feishu.py`、`tests/test_feishu_tool_delivery.py`、`tests/test_feishu_tool_formatting.py`。

任务管理 API 要求内部 JWT 带有 `aud=xpeech:feishu-schedule`，从验签后的 `sub` 读取用户 ID，忽略 `x-user-id`。
`POST /schedules` 返回 `{"task": {...}}`，
`GET /schedules` 返回 `{"tasks": [...]}`，`DELETE /schedules/{job_id}` 返回
`{"job_id": "...", "cancelled": true}`。飞书通道的交互聊天和非交互任务都可使用四个定时工具（单次、周期、查询、取消）。

部署必须保持单副本、单 worker；任务表为 `feishu_scheduled_jobs`，不加载旧任务表。
关闭时停止调度并取消执行中的 HTTP 请求，再关闭连接和客户端。后台结果不提供持久化补发。

工具调用沿用 backend 的数组格式，结果以 `id` 对应调用。执行确认包含 `type`、`title`、`description`。

`[feishu]` 的 `output_mode` 可设为 `detailed`（默认）或 `brief`。详细模式单独展示思考、工具调用详情和流式回复。

简要模式每轮共用一张默认折叠的工具卡，标题显示“工作中…”、“已完成”或“已中断”。展开后按发生顺序列出思考摘要、回复摘要、工具名称、参数预览和状态。思考和回复各占一行，每行最多 160 个字符。工具返回时在原位标为「已结束」。列表最多 3000 字符，记录较多时缩短各行，超过 60 条时标明省略条数并保留最近 60 条。

收到 `token_usage` 后，先将最后一段正文作为新的回复卡片发送，再单独发送词元统计。回复卡发送成功后，工具卡只保留思考摘要、中间回复和工具记录。若本轮中断或发送失败，已显示的摘要会保留。执行确认、追问和文件各自发送。
