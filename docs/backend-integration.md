# Xpeech API 对接文档

面向需要通过 HTTP 接口直接对接 Xpeech Agent 的外部系统。读完本文可以完成：JWT 认证、发起对话并消费 SSE 事件流、处理表单追问与工具执行确认、处理 `send_file` 文件下载，以及使用同步接口和 JSON 输出模式。

- 默认地址：`http://<host>:7878`，下文以 `http://localhost:7878` 举例；实际地址以部署配置为准。
- 健康检查：`GET /health`，无需认证，返回纯文本 `ok`。
- OpenAPI 文档：`GET /docs`（Swagger UI），也可使用 `/redoc`、`/openapi.json`。
- 本文接口面向服务到服务调用。Web 客户端的 `/api/chat_sync`、`/api/answer`、`/api/files` 等是独立的代理接口：普通页面使用登录 Cookie，嵌入页面使用业务系统签发的用户 JWT；不能直接按本文的 backend 地址调用这些代理路径。
- 网站嵌入、前端文件预览和窗口控制请参阅 [Web 客户端集成文档](../xpeech/subapp/channel/web_client/README.md)。嵌入模式使用自定义通道（例如 `crm`），不使用保留通道 `internal`、`web_client`、`feishu`。

---

## 1. 整体交互模型

```text
你的系统                                      Xpeech API
  |                                               |
  |-- 本地签发 JWT，或 POST /token --------------->|  获得短期 Bearer Token
  |                                               |
  |-- POST /chat（SSE 长连接，一条消息）----------->|
  |<------------- text/event-stream ---------------|  持续推送 Agent 事件
  |      assistant / thinking / tool_call / ...     |
  |                                               |
  |   [若收到 question 事件]                       |
  |-- POST /answer（另一条请求）--------->|  原 /chat 连接保持打开
  |<------------- SSE 流继续 ----------------------|  Agent 恢复执行
  |                                               |
  |   [若收到 send_file 事件]                      |
  |-- GET /files?path=... ------------------------>|  下载用户工作区文件
  |                                               |
  |<------------- token_usage，随后 EOF -----------|  常规对话完成
```

核心约定：

1. **一次 `/chat` 请求 = 一轮对话**。请求体是一条用户消息，响应是一条 SSE 事件流；以流正常关闭（EOF）作为整轮完成信号。常规对话在结束前发送 `token_usage`，纯命令可能直接结束。
2. **JWT `sub` 标识用户，`x-session-id` 标识会话**。同一通道、同一用户、同一会话的流式多轮消息共享历史上下文；同一用户的不同会话共享文件工作区和记忆。
3. **同一用户、同一会话只允许一个进行中的 `/chat` 请求**，重复请求返回 `409`。`/chat_sync` 不占用会话并发锁，可与 `/chat` 或其他同步调用并发。收到 `question` 时原流仍在运行，应通过另一条请求提交答案。
4. **业务请求使用通道 JWT**。聊天、答题、文件和技能接口还必须包含用户 `sub`；不能使用内部服务 JWT 代替。

不需要流式返回时，可调用 `POST /chat_sync`，一次性获取事件列表，见第 3.4 节。

---

## 2. JWT 认证

Xpeech 与调用方共享通道密钥，API 通过标准请求头校验：

```http
Authorization: Bearer <access_token>
```

### 2.1 密钥与 Token 结构

服务端在 `conf.toml` 中为每个通道配置独立密钥。以下以 `web_client` 为例；自建系统也可以使用独立通道（如 `crm`）：

```toml
[jwt]
secret_key = "replace-with-an-internal-secret-of-at-least-32-characters"
algorithm = "HS256"
access_token_expire_seconds = 60

[jwt.channels.web_client]
secret_key = "replace-with-a-distinct-web-client-secret-at-least-32-characters"

[jwt.channels.feishu]
secret_key = "replace-with-a-distinct-feishu-secret-at-least-32-characters"

[jwt.channels.crm]
secret_key = "replace-with-a-distinct-crm-secret-at-least-32-characters"
```

| 项 | 约定 |
| --- | --- |
| 签名密钥 | 使用 `jwt.channels.<通道名>.secret_key`，长度至少 32；内部密钥和所有通道密钥必须互不相同 |
| 算法 | 默认 `HS256`，支持 `HS256` / `HS384` / `HS512`，签发方与服务端配置保持一致 |
| JWT header `kid` | 必填，值为已配置的通道名，例如 `web_client`、`feishu`、`crm`；不能使用保留名 `internal` |
| JWT payload `exp` | 必填，过期时间；服务端签发时有效期由 `jwt.access_token_expire_seconds` 决定，取值 1–60 秒，默认 60 秒；自行签发也应遵循此配置 |
| JWT payload `sub` | 用户接口必填，用作稳定的用户 ID，规则见第 3.1 节 |

`jwt.secret_key` 仅供 backend、飞书任务 API 等内部服务互信。内部 JWT 不带 `kid` 或 `sub`，不能调用本文的聊天、答题、文件、技能接口；`/statistics` 及其子接口、飞书内部任务管理接口也不属于外部通道的权限范围。

通道名就是 JWT header 的 `kid`，由服务端按验签后的 `kid` 读取，接入方不能通过 payload、请求头或元数据覆盖。内建技能与 MCP 使用 `filter` 过滤表达式：省略 `filter` 的资源为公共资源，一律展示或注册；配置 `filter` 的资源仅在表达式求值为真时可见。用户工作区技能由用户自己放置，不受过滤表达式限制。表达式为 Python 布尔表达式极小子集，内置 `channel("...")`（匹配通道名）、`org("...")`（匹配组织前缀）与 `user_id("alice", "bob")`（区分大小写精确匹配任一已鉴权用户 ID，对外请求为 JWT `sub`）三个短名函数，服务端按白名单解析求值，不使用 eval。

`org()` 依赖服务端通过 `[extra_user_info].command_extra_user_info_template` 查询当前已鉴权 `user_id` 的额外信息，再用 `user_organization_claim` 的 jq 表达式从 stdout JSON 提取组织字符串。命令必须包含 `${user_id}` 或 `$user_id`，默认超时 10 秒，成功 JSON 结果按用户缓存 1 小时；JWT 或请求元数据不能覆盖组织。无查询命令、查询失败或空结果时组织视为未知，`org()` 不匹配任何前缀。OAuth2 的 `username_source` 为 `oauth2`（默认）时，使用服务商自己的 `username_claim`；为 `extra_user_info` 时，使用 `[extra_user_info].username_claim`。OAuth2 未提取到非空名称时，使用 `[web_client]` 下所有服务商共用的固定值 `fallback_username`，未配置固定值则登录失败。渠道创建用户并向 backend 传递非空的 `sender_name`。同一用户 ID 冲突时原子覆盖用户名。过滤表达式的完整语法与配置示例见 README。

### 2.2 方式 A：本地签发（业务系统推荐）

持有通道密钥的可信后端可以直接签发 JWT，省去一次网络往返：

```python
from datetime import UTC, datetime, timedelta

import jwt  # pip install pyjwt


def create_xpeech_token(secret: str, user_id: str, kid: str = "web_client") -> str:
    return jwt.encode(
        {"exp": datetime.now(UTC) + timedelta(seconds=60), "sub": user_id},
        secret,
        algorithm="HS256",
        headers={"kid": kid},
    )
```

示例使用默认算法和有效期；服务端调整配置后，签发方需同步调整。密钥只保存在可信后端，不下发到浏览器或移动端。

### 2.3 方式 B：调用 `POST /token` 换取

该接口主要用于 Swagger UI 调试，也可由可信后端调用。**通道凭据通过 HTTP Basic 传入，用户 ID 通过表单 `username` 传入**：

```http
POST /token
Authorization: Basic <base64(channel:channel_secret)>
Content-Type: application/x-www-form-urlencoded

username=demo-user
```

```bash
curl -sS --fail-with-body -X POST "http://localhost:7878/token" \
  --user "web_client:<jwt.channels.web_client.secret_key>" \
  --data-urlencode 'username=demo-user'
```

成功响应：

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer"
}
```

- 返回的用户 Token 同时包含通道 `kid` 和用户 `sub`。表单 `username` 留空时只签发通道 Token，不能调用用户接口。
- 凭据错误返回 `401`，`detail` 为 `Incorrect JWT secret`，响应头带 `WWW-Authenticate: Basic`。
- 成功响应带 `Cache-Control: no-store` 和 `Pragma: no-cache`。
- Swagger UI 的 `client_id` 填通道名、`client_secret` 填对应密钥，凭据位置选择 Authorization header；`username` 填用户 ID，`password` 留空。

### 2.4 刷新与认证失败

未携带、无效或过期的 Bearer Token，以及缺少或非法用户 `sub`，均返回 `401`。建议**每次 API 调用前重新签发或换取 Token**，尤其是等待用户答题后或下载文件前。

SSE 一旦建立，不会因 Token 在流中途过期而中断；`/answer`、`/files` 是独立请求，仍需携带有效 Token。答题、下载和技能请求应使用与聊天相同的用户 `sub`。

### 2.5 飞书用户授权

`/chat` 和 `/chat_sync` 不再支持通过请求注入飞书用户令牌。飞书命令使用 `lark-skills` 和 `lark-cli-auth`，通过令牌容器管理用户授权。

---

## 3. 发起对话 `POST /chat`

通过表单发送一条用户消息，以 SSE 返回 Agent 的执行过程。

### 3.1 用户、会话与请求头

| 头或声明 | 必填 | 说明 |
| --- | --- | --- |
| `Authorization` | 是 | `Bearer <token>`，见第 2 节 |
| JWT `sub` | 是 | 用户 ID，长度 1–128，只允许 ASCII 字母、数字、空格、连字符 `-` 和下划线 `_` |
| `x-session-id` | `/chat`、`/chat_sync`、`/chat/status`、`/chat/stop`、`/answer` 必填 | 规范的小写连字符 UUIDv7，例如 `018f0000-0000-7000-8000-000000000001`。每次同步执行请生成新 ID。 |
| `x-sender-name` | 是 | 展示用名称，不能为空或纯空白，非 ASCII 字符使用 UTF-8 URL 编码 |
| `Accept` | 建议 | `text/event-stream` |

例如 `quote("张三", safe="")` 对应：

```http
x-sender-name: %E5%BC%A0%E4%B8%89
```

用户身份只取已验签 JWT 的 `sub`，对外接口忽略 `x-user-id` 请求头。响应在有对应值时回传 `x-user-id` 和 `x-channel`。

流式会话历史按 `channel + user_id + session_id` 隔离；并发限制按 `user_id + session_id` 判断。换一个会话 ID 可以开启独立历史，**不会隔离同一用户的文件工作区与记忆**。流式模式的所有会话都会注册后台任务工具；同步模式会禁用这些工具。

### 3.2 请求体（form 表单）

无附件时可以使用 `application/x-www-form-urlencoded`；带附件时必须使用 `multipart/form-data`。

| 字段 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `content` | 是 | — | **JSON 字符串**，文本块列表，例如 `[{"text":"你好"},{"text":"第二段"}]`；目前仅支持文本块；文本中加入完整标记 `::请严格以JSON格式回复::` 可启用 JSON 输出，见第 3.5 节 |
| `session_metadata` | 否 | `"{}"` | **JSON 字符串**，元数据对象，例如 `{"sender_id":"u-123"}`；值请使用字符串 |
| `files` | 否 | 空 | multipart 文件字段，可重复多个；附件保存到用户工作区的 `attachments/YYYY-MM-DD/` 下，重名自动加序号 |

`content`、`session_metadata` 是表单里的字符串，不能把整个请求发送为 `application/json`。非法 JSON 返回 `422`；`session_metadata` 必须为对象。渠道由 JWT `kid` 决定，元数据中的 `channel` 键会被丢弃。

渠道服务端可在 `[extra_user_info]` 中配置 `session_metadata_claims = { department = ".department", employee_number = ".employee_number | tostring" }`，从额外用户信息 JSON 注入字段。飞书与 Web 渠道在转发聊天请求前按已鉴权用户 ID 查询并拼接 `session_metadata`，同名字段以渠道服务端提取值为准。每个 jq 表达式必须返回唯一的字符串，空字符串会保留，数字可通过 `tostring` 转换。映射默认 `{}`，配置映射时须提供 `command_extra_user_info_template`。命令以非零状态退出时记录告警，并按用户缓存无结果最多一小时。这种情况下不注入这些字段，客户端同名字段也不转发；其他查询错误或字段提取失败仍会终止转发。

消息时间由服务端记录，当前接口不提供 `timestamp` 表单参数。

最小请求：

```bash
curl -N --fail-with-body -X POST "http://localhost:7878/chat" \
  -H "Authorization: Bearer <JWT>" \
  -H "x-session-id: 018f0000-0000-7000-8000-000000000001" \
  -H "x-sender-name: demo-user" \
  -H "Accept: text/event-stream" \
  -F 'content=[{"text":"你好，请介绍一下自己"}]'
```

### 3.3 响应与内置命令

响应 `Content-Type: text/event-stream`，事件格式见第 4 节。HTTP `200` 表示请求通过校验、流已建立；Agent 的后续执行通过事件流返回。

在流式接口中，`content` 只有一个文本块且去除首尾空白后以 `/` 开头时，优先处理内置命令：

| 指令 | 行为 |
| --- | --- |
| `/help` | 返回指令说明 |
| `/new` | 总结并保存记忆，然后清空当前会话历史；可拼接正文，如 `/new 帮我规划下一季度工作` |
| `/clear` | 直接清空当前会话历史，不做记忆总结；同样支持拼接正文 |
| 其他 `/xxx` | 返回未识别提示 |

命令通过 `command` 事件回显。没有后续正文的纯命令会直接结束流，**不保证发送 `token_usage`**。系统提示（如压缩上下文）也可能通过 `command` 返回。

### 3.4 同步接口 `POST /chat_sync`

与 `/chat` 一样，调用方必须提供 `x-session-id`。**每次同步执行请生成新的 UUIDv7**，避免覆盖已有会话历史。
接口等待 Agent 运行结束后一次性返回 JSON 事件列表。以下示例在项目根目录运行。

```bash
SESSION_ID="$(uv run python -c 'from uuid6 import uuid7; print(uuid7())')"
curl --fail-with-body -X POST "http://localhost:7878/chat_sync" \
  -H "Authorization: Bearer <JWT>" \
  -H "x-session-id: $SESSION_ID" \
  -H "x-sender-name: demo-user" \
  -F 'content=[{"text":"你好，请介绍一下自己"}]'
```

```json
[
  {"event":"user","turn_id":"018f0000-0000-7000-8000-000000000002","context":"你好，请介绍一下自己"},
  {"event":"assistant","turn_id":"018f0000-0000-7000-8000-000000000002","context":"你好！我是 Xpeech Agent。"},
  {"event":"token_usage","turn_id":"018f0000-0000-7000-8000-000000000002","context":"{\"大模型请求次数\":1}"}
]
```

- 保留事件顺序，合并连续的 `assistant`、`thinking` 分片，过滤 `assistant_end`、`thinking_end`；文本不会跨结束标记合并，其他事件保留。
- 与 `/chat` 共享用户工作区，不占用会话并发锁。同步执行从空历史开始，按 `channel + user_id + session_id` 保存本轮历史。复用相同组合会覆盖该会话的历史。需要连续多轮上下文时请使用 `/chat`。
- 与同通道的流式聊天使用相同的工具和技能。调用需要用户确认或回答时，立即返回 `success: false` 的 `tool_call_result`，不发送确认或追问事件。飞书通道可正常创建、查看和取消调度任务。
- 同步模式不拦截 `/help`、`/new`、`/clear` 等内置命令，这些内容按普通消息处理。
- 客户端和网关需为整个任务设置足够的等待时间。

### 3.5 JSON 输出模式

`/chat`、`/chat_sync` 根据本次用户消息中的完整标记 `::请严格以JSON格式回复::` 判断是否启用 JSON 输出，不再通过 `json_output` 表单参数控制。服务端需启用：

```toml
[llm]
support_json_output = true
```

在 `content` 的文本块中加入该标记，并说明目标 JSON 结构，例如：

```json
[{"text":"列出三个新闻源，返回包含 name 和 url 字段的对象。::请严格以JSON格式回复::"}]
```

标记必须完整、精确匹配，前后的 `::` 均不可省略。不带符号的“请严格以JSON格式回复”、缺少任一侧符号或普通的 `JSON` 字样都不会触发。
标记保留在发送给模型的原始文本中，仅本次请求生效，不从历史消息继承。
触发后为模型请求添加 `response_format={"type":"json_object"}`，不会额外修改提示词。

未启用能力时返回 `400`，`detail` 为 `The configured model does not support JSON output`，发生在 SSE 建立前。启用后响应格式保持不变：流式接口仍返回 SSE，同步接口仍返回事件列表。模型输出位于 `assistant.context` 中；流式分片需先拼接，再解析完整的 JSON 文本。

### 3.6 停止生成 `POST /chat/stop`

通过独立请求停止当前用户指定会话的 SSE 生成任务：

```bash
curl --fail-with-body -X POST "http://localhost:7878/chat/stop" \
  -H "Authorization: Bearer <JWT>" \
  -H "x-session-id: 018f0000-0000-7000-8000-000000000001"
```

无需请求体或 `x-sender-name`。用户取已验签 JWT 的 `sub`，会话取 `x-session-id`；不会停止其他用户
或其他会话的任务。返回 HTTP `200`，响应为 `{"stopped": true}` 或 `{"stopped": false}`：

- `true`：生成任务已退出，占用的大模型并发名额已归还。排队等待名额、模型响应及用户回答时均可停止。
- `false`：当前用户的该会话没有活跃生成任务；重复调用安全。

原 SSE 流随后正常结束，已进入网络缓冲区的事件仍可能到达，不保证发送 `assistant_end`、
`thinking_end` 或 `token_usage`；客户端应在 EOF 时结束展示。会话并发锁在原响应结束后释放。
Agent 通过 `finally` 保存已经加入上下文的消息，停止请求会等待这次保存收尾。
本接口仅停止 `/chat`，不作用于 `/chat_sync` 或已提交的后台定时任务。
停止请求需要有效 JWT；原聊天的 JWT 已过期时应重新签发。
多实例部署须让 `/chat/stop` 和 `/chat` 按 JWT `sub` 落到同一 backend 进程。

Web 客户端提供 `POST /api/chat/stop` 代理，复用现有登录 Cookie 或嵌入 JWT 认证及会话校验。

### 3.7 会话占用状态 `GET /chat/status`

携带用户 JWT 和 `x-session-id`，返回 `{"active": true}` 或 `{"active": false}`，响应禁止缓存。
状态取自会话并发锁，覆盖生成、排队及响应清理阶段。多实例部署须与 `/chat` 按 JWT `sub` 路由到同一进程。

Web 客户端通过 `GET /api/chat/status` 代理查询。聊天连接意外断开或收到 `409` 后，保持本轮等待状态，
轮询至 `active` 为 `false` 再恢复发送按钮。状态暂时查询失败时继续等待；不会自动重新发送原消息。

---

## 4. SSE 事件流协议

### 4.1 线上格式

每条事件通过标准 SSE `data:` 字段发送，**事件类型放在 JSON 的 `event` 中，SSE 层不设置 `event:` 名称**：

```text
data: {"event":"user","turn_id":"018f0000-0000-7000-8000-000000000002","context":"你好"}

data: {"event":"assistant","turn_id":"018f0000-0000-7000-8000-000000000002","context":"你好"}

data: {"event":"assistant","turn_id":"018f0000-0000-7000-8000-000000000002","context":"，有什么可以帮你？"}

data: {"event":"assistant_end","turn_id":"018f0000-0000-7000-8000-000000000002","context":""}

data: {"event":"token_usage","turn_id":"018f0000-0000-7000-8000-000000000002","context":"{\"上下文使用率\":\"1.36% (2k / 147k)\",\"输入 Token\":1230,\"输出 Token\":567,\"总 Token\":1797,\"会话时长\":\"5秒\",\"大模型请求次数\":1}"}

```

统一结构：

```json
{
  "event": "<事件类型>",
  "turn_id": "<UUIDv7>",
  "context": "<字符串型载荷>"
}
```

解析约定：

- **`context` 始终是字符串**。纯文本直接使用；结构化事件需要对 `context` 再执行一次 `JSON.parse` / `json.loads`。
- **`turn_id` 标识一次 Agent loop**。同一 loop 的模型分片、工具事件、统计，以及入队请求的 `user` 和 `command` 事件均使用相同的 ID。每次开启新的 loop 生成一个新 ID。
- SSE 按空行分隔事件。TCP chunk 可能只包含半个事件或多个事件，不能直接逐 chunk 解析 JSON。
- 忽略以 `:` 开头的 SSE 注释和保活行；不要依赖注释内容或 SSE 的 `event:` 字段。
- 流是一次性的，没有 `id:` / `Last-Event-ID` 续传机制。
- `/chat` 使用 POST，浏览器原生 `EventSource` 仅支持 GET；请使用 `fetch` + `ReadableStream` 或支持 POST 的 SSE 客户端。Python 可使用 `httpx` + `httpx-sse`。

### 4.2 事件类型一览

| `event` | `context` 格式 | 含义与处理方式 |
| --- | --- | --- |
| `user` | 用户文本与附件名 | 服务端回显，作为已接收请求的首条事件 |
| `thinking` | 纯文本增量片段 | 思考过程，按顺序拼接，可按业务需要展示或隐藏 |
| `thinking_end` | `""` | 当前思考段结束 |
| `assistant` | 纯文本增量片段 | 回复正文，按顺序拼接到当前正文段 |
| `assistant_end` | `""` | 当前正文段结束；工具调用前后可能有多个正文段 |
| `tool_call` | JSON 字符串：`[{"tool_call_id":"<id>","name":"<tool_name>","arguments":{参数对象}}, ...]` | 一批工具调用；按对象字段读取 |
| `tool_call_result` | JSON 字符串：`{"tool_call_id":"<id>","name":"<tool_name>","result":结果,"duration_seconds":耗时秒数,"success":布尔值}` | 单次工具调用的结果，后台回执额外包含 `background_task_id` 字符串 |
| `question` | `QuestionContext` 的 JSON 字符串 | 表单追问，见第 5 节 |
| `execution_confirmation` | `ExecutionConfirmationContext` 的 JSON 字符串 | 工具执行确认，见第 5 节 |
| `send_file` | 用户工作区内的文件路径 | 例如 `outputs/report.pdf`，将原值传给 `/files` 下载，见第 6 节 |
| `command` | JSON 字符串：`{"type":"raw","content":"上下文已清空"}` | 内置命令回复或系统提示，`type` 为 `raw` 或 `markdown` |
| `token_usage` | 指标的 JSON 字符串 | 含 `上下文使用率`、`上下文明细`、`输入 Token`、`输出 Token`、`总 Token`、`会话时长`、`大模型请求次数`。常规对话的末尾统计 |

Token 消耗按本次请求内所有模型调用汇总，包括工具调用前后的多轮请求，以及上下文压缩、记忆整理等内部模型调用。
`输入 Token`、`输出 Token` 使用模型提供方返回的用量；`总 Token` 为累计输入与输出用量之和。
某次调用未返回某项用量时，该次用量按 `0` 累计。三个用量字段和 `大模型请求次数` 均为顶层原始整数，由客户端格式化。
网页端直接显示低于 1,000 的数值，达到 1,000 或 1,000,000 时分别以 `k` 或 `m` 向下取整显示。
`上下文使用率` 由后端用独立 vLLM 服务对各内容块执行聊天模板分词后汇总，并返回格式化字符串。

客户端先检查 `tool_call_result` 对象中的可选字段 `background_task_id`，无需解析 `result` 文本。
有该字段时，`success: true` 仅表示成功取得后台回执。首次调用显示“已转入后台执行”，
`wait_tool` 等待后任务仍在运行时显示“仍在后台执行”，两者携带相同的 `background_task_id`。
没有该字段时，按 `success` 显示本次调用的成功或失败状态。
模型通过 `wait_tool` 取回结果，客户端无需主动轮询。每次等待都有独立的 `tool_call_id`，
最终结果在对应的 `wait_tool` 事件中返回，不再携带 `background_task_id`。
已返回任务 ID 的调用在本轮结束、停止或断开后继续执行。backend 将状态和结果缓存在
`<cache_path>/background-tool-results/<user_id>/session=<session_id>/<task_id>.json`。
缓存可用时，同一用户在同一会话中可凭原 `task_id` 跨轮次重复读取输出或错误。
发送文件和问卷由前台工具触发，`wait_tool` 只返回普通结果或错误。
`/clear` 和 `/new` 不取消后台任务，也不删除缓存。Compose 默认不挂载缓存目录，副本间不共享结果。
容器重建、缓存清理或切换副本后，原任务 ID 可能无法查询。进程异常退出后，遗留的运行状态到期时会返回工具错误。
调用方每次请求 `/chat_sync` 时应生成新的 `session_id`，模型需在返回前读取所需结果。

`tool_call` 一次包含一批调用，例如解析其 `context` 后得到：

```json
[
  {"tool_call_id": "call-1", "name": "shell", "arguments": {"command": "echo hello"}}
]
```

`tool_call_result` 每个事件包含一个结果对象，例如：

```json
{"tool_call_id": "call-1", "name": "shell", "result": "hello", "duration_seconds": 0.12, "success": true}
```

`tool_call_id` 为工具调用 ID，`name` 为工具名，`arguments` 为原始调用参数，`result` 为执行结果，`duration_seconds` 为耗时秒数。并行调用的结果按完成顺序逐条发送，可能与调用顺序不同；请使用 `tool_call_id` 匹配对应调用并更新状态。不要再按旧版数组位置解包调用，或读取结果对象的 `id`。

`success` 为 `false` 时应显示失败状态，不要根据结果是否包含某个单词判断成败。执行确认被取消、超时或回复格式异常时，也会返回 `success: false`。需要用户确认的工具，其耗时包含等待回答的时间和确认后的执行时间；普通表单追问的耗时包含等待用户回答的时间。

普通工具调用按原始参数展示。收到 `execution_confirmation` 时，使用该事件正文展示确认卡片。

**`send_file`、`ask_user_question` 的成功调用也会出现在 `tool_call_result` 中**：文件结果为 `文件已发送：<路径>`，追问结果为用户回答或超时默认答案。展示文件和问题表单时请使用专属事件，避免重复处理。

### 4.3 典型事件时序与结束判断

```text
thinking → ... → thinking_end
assistant → ... → assistant_end       （可选的中间说明）
tool_call
  ├─ question → 等待回答              （可选）
  ├─ execution_confirmation → 等待确认 （可选）
  └─ send_file                        （可选）
tool_call_result                     （每条结果一个事件，可能连续出现多次）
assistant → ... → assistant_end       （后续回复）
token_usage
EOF                                  （本轮连接关闭）
```

一轮可能多次循环「模型 → 工具 → 模型」。收到 `assistant_end`、`question`、`execution_confirmation` 或 `send_file` 后继续读取事件。

**以 SSE 正常 EOF 作为本轮完成信号**，并在 EOF 时兜底结束尚未收到 `*_end` 的展示段。常规对话末尾有 `token_usage`，但纯命令可能没有；网络或解析异常造成的中断应单独处理，见第 7.2 节。

---

## 5. 表单追问与执行确认

Agent 通过 `question` 事件发出表单，通过 `execution_confirmation` 事件请求执行确认。提交回答时保持原 `/chat` SSE 连接打开。

同一会话一次只等待一个答复。等待期间请继续读取 SSE，同批其他工具仍可发送 `send_file` 和 `tool_call_result`，包括后台任务回执。收到其他工具的结果时保留当前表单。用户确认后，下一项交互可能在已确认工具执行完毕前出现。

### 5.1 事件正文

两类事件的 `context` 都是 JSON 字符串。每张卡片应保存原事件的 `event` 和解析后的 `context.interaction_id`，提交时分别用作 `interaction_type` 和 `interaction_id`。

#### 表单追问 `question`

```json
{
  "interaction_id": "8cce1b5d52d14d8bbc8354ac85ba3258",
  "questions": [
    {
      "question": "本次部署使用哪个环境？",
      "header": "部署环境",
      "multi_select": false,
      "options": [
        {"label": "测试环境", "description": "先验证配置和发布流程"},
        {"label": "生产环境", "description": "发布到生产服务"}
      ]
    }
  ]
}
```

| 键 | 说明 |
| --- | --- |
| `interaction_id` | 本次交互的唯一 ID，提交时原样传回 |
| `questions` | 1 到 4 道题。每项包含题干 `question`、最多 12 字符的短标签 `header`、2 到 4 个 `options` 和 `multi_select` |
| `questions[].options` | 每个选项包含 `label` 和 `description`，提交答案时使用 `label` |
| `questions[].multi_select` | `true` 允许多选，默认 `false` |

Web 每页展示一道题，可返回修改或跳过，最后一页统一提交。飞书按顺序展示所有题目，用分割线分隔。
两端都在每道题下提供选填的「其他补充…」输入框。只填文字时，用该文字作为该题的答案。

#### 执行确认 `execution_confirmation`

```json
{
  "interaction_id": "47a057a892a14d4d8e0ecd64833c25be",
  "title": "删除 test 文件夹",
  "description": "删除前请确认 test 中没有需要保留的文件。",
  "tool_call_id": "call-1",
  "tool_name": "shell",
  "arguments": {"command": "rm -rf test"},
  "timeout_seconds": 300
}
```

以下字段都必填。

| 键 | 说明 |
| --- | --- |
| `interaction_id` | 本次交互的唯一 ID，提交时原样传回 |
| `title` | 确认标题，未指定文案时由 Agent 填入「执行确认」 |
| `description` | 本次待执行操作的说明 |
| `tool_call_id` | 对应 `tool_call` 的调用 ID，用于关联后续结果 |
| `tool_name`、`arguments` | 待执行的工具名和实际参数。工具无参数时 `arguments` 为 `{}` |
| `timeout_seconds` | 等待确认的秒数，当前执行确认是 300 秒 |

客户端显示“确认”和“取消”两个操作，通过第 5.2 节的 `answer` 表单字段分别提交纯文本 `confirm` 和 `cancel`。

确认卡片使用本事件的 `title`、`description` 展示确认文案；普通工具调用仍按原始参数展示。
确认后工具才会执行，取消后不会执行。后续通过具有相同 `tool_call_id` 的 `tool_call_result` 更新转入后台、完成或失败状态。

### 5.2 提交回答 `POST /answer`

回答与聊天使用两条独立 HTTP 请求：

```http
POST /answer
Authorization: Bearer <new-token>
x-session-id: <与 /chat 相同的会话 ID>
Content-Type: application/x-www-form-urlencoded

answer=confirm&interaction_id=47a057a892a14d4d8e0ecd64833c25be&interaction_type=execution_confirmation
```

| 项 | 说明 |
| --- | --- |
| JWT `sub` | 必须与原 `/chat` 相同，答题时使用新 Token |
| `x-session-id` | 必须与正在等待的 `/chat` 相同 |
| `interaction_id` | 必填表单字符串，取自原事件的 `context.interaction_id`，每次交互都不同 |
| `interaction_type` | 必填表单字符串，取自原事件的 `event`，只接受 `question` 或 `execution_confirmation` |
| `answer` | 必填表单字符串。回复 `question` 时填写 Markdown，回复 `execution_confirmation` 时填写 `confirm` 或 `cancel` |
| `extra_data` | 可选表单字符串，内容为 JSON 对象，例如 `{"selection":{"ids":[1,2]}}`。接口仅校验格式，不将附加数据传给 Agent |

表单回答以 Markdown 有序列表提交。行首编号是题目在表单中的序号，从 1 开始。每项使用事件中的题干，箭头后接单行 JSON 对象。
`choices` 是所选选项的 `label` 数组，单选也使用数组。`supplement` 是补充文字，未填写时使用空字符串。
跳过的题目省略，后续题目保留原序号。只填写补充文字时，`choices` 使用空数组。

```markdown
1. 本次部署使用哪个环境？ → {"choices":["测试环境"],"supplement":""}
2. 需要部署到哪些区域？ → {"choices":["上海","北京"],"supplement":"先发布上海"}
```

成功响应（HTTP `200`）：

```json
{"message":"Answer received"}
```

Agent 被唤醒，原 `/chat` SSE 继续推送。表单也可以使用 `multipart/form-data` 提交。

- 缺少必填字段、交互 ID 为空、类型无效或 `extra_data` 无法解析为 JSON 对象时返回 `422`。
- 交互已结束、重复提交、ID 或类型与当前等待项不匹配时返回 `409`。当前等待项保持不变，请勿用新卡片的 ID 重试旧答案。

### 5.3 超时行为与前后端协作

等待时间为 **300 秒**，接入方应在 5 分钟内提交，并及时关闭过期表单：

- 表单追问超时后以 `User timeout answering the question` 作为默认答案继续处理。
- 执行确认取消、超时或回复格式异常时，Agent 跳过待确认工具，并通过 `success: false` 的工具结果说明原因。

这些情况不会自行关闭原 SSE 流，Agent 可以继续处理后续任务。`Answer received` 仅表示答案已送达，不代表工具执行成功；执行状态由 `tool_call_result` 的 `background_task_id` 和 `success` 共同确定。

接入后端可通过 WebSocket 或 SSE 向前端转发事件类型、含交互 ID 的表单和业务会话标识。用户提交后，接入后端使用原用户和会话调用 `/answer`，同时保持原 `/chat` 连接。

---

## 6. `send_file`：文件下发与下载

### 6.1 事件示例

```text
data: {"event":"send_file","turn_id":"018f0000-0000-7000-8000-000000000002","context":"outputs/report.pdf"}

```

`context` 是**用户工作区内的文件路径字符串**，不是 URL。通常是相对路径，也可能是工作区内的合法绝对路径；下载时原样传给查询参数 `path`，无需自行拼接用户目录。

### 6.2 下载接口 `GET /files`

```http
GET /files?path=outputs/report.pdf
Authorization: Bearer <new-token>
```

| 项 | 说明 |
| --- | --- |
| JWT `sub` | 与生成文件的聊天使用相同用户 |
| 查询参数 `path` | `send_file.context` 原值，通过 HTTP 客户端进行 URL 编码 |
| `x-session-id` | 下载接口不需要此请求头，文件按用户工作区定位 |

```bash
curl --fail-with-body --get "http://localhost:7878/files" \
  -H "Authorization: Bearer <JWT>" \
  --data-urlencode 'path=outputs/report.pdf' \
  --output report.pdf
```

- 成功返回二进制文件，`Content-Disposition` 带建议文件名。
- 路径越出用户工作区返回 `403`，`detail` 为 `File is outside the workspace`。
- 文件不存在或目标不是文件时返回 `404`，`detail` 为 `File not found`。

同一用户的多个会话共享工作区；切换 `session_id` 不会改变文件可见范围。

Web 客户端会将文件显示为带下载按钮的卡片，`.docx`、`.xls/.xlsx`、`.pptx`、`.md/.markdown`
额外提供预览；旧版 `.doc/.ppt` 及其他格式仍可下载。预览读取同一文件下载接口，没有新增 backend
预览接口，也没有改变 `send_file` 事件结构。嵌入窗口由用户手动控制大小，打开或关闭预览不会
自动最大化或还原。前端接入方法和 `getFile()`、`downloadFile()` 等接口见
[Web 客户端集成文档](../xpeech/subapp/channel/web_client/README.md)。

### 6.3 给 Agent 上传文件

直接在 `/chat` 或 `/chat_sync` 中重复传入 `files` multipart 字段：

```bash
curl -N --fail-with-body -X POST "http://localhost:7878/chat" \
  -H "Authorization: Bearer <JWT>" \
  -H "x-session-id: 018f0000-0000-7000-8000-000000000001" \
  -H "x-sender-name: demo-user" \
  -F 'content=[{"text":"请分析这些附件"}]' \
  -F 'files=@report.pdf' \
  -F 'files=@chart.png'
```

文件保存在 `attachments/YYYY-MM-DD/<原文件名>`，重名自动加序号，Agent 可以直接在工作区读取。

---

## 7. 约束与错误码

### 7.1 并发与会话

| 场景 | 行为 |
| --- | --- |
| 同一用户、同一会话已有进行中的 `/chat` | 新的 `/chat` 请求返回 `409`，`detail` 为 `Session '<id>' already has an active chat request`；`/chat_sync` 不受此限制 |
| 同一通道的上一轮 `/chat` 结束后发下一条消息 | 正常，沿用该用户、会话的流式历史 |
| 同一用户换新会话 ID 或换通道 | 隔离流式历史，文件工作区与记忆仍共享 |
| 不同用户使用相同会话 ID | 按用户隔离 |
| `x-session-id` 缺失、空值或非规范 UUIDv7 | `/chat`、`/chat_sync`、`/chat/status`、`/chat/stop`、`/answer` 返回 `422` |

请以响应结束作为释放本地会话队列的时机；收到 `token_usage` 后继续读取至 EOF，再发送下一轮。

### 7.2 错误码与中断处理

| 状态码 | 场景 | `detail` 示例或处理建议 |
| --- | --- | --- |
| `400` | 服务端不支持请求的 JSON 输出模式 | `The configured model does not support JSON output` |
| `401` | JWT 缺失、无效、过期，`kid` 不合法，用户 `sub` 缺失/非法，或 `/token` 凭据错误 | `Invalid or expired bearer token` / `Incorrect JWT secret`；修正身份或重新签发 |
| `403` | 文件路径越界，或非 Feishu 通道访问后台消息 | `File is outside the workspace` 等 |
| `404` | 下载文件不存在 | `File not found` |
| `409` | `/answer` 交互已结束、重复提交、ID 或类型不匹配 | 核对原卡片的交互 ID 和事件类型 |
| `409` | 同一用户、同一会话并发 `/chat` | 等待现有请求结束，按会话排队 |
| `422` | 必填头缺失、会话 ID 非法、用户名空白或非法 UTF-8、JSON 字符串非法等 | `Invalid session_id` / `Invalid JSON format` 等；修正参数 |
| `500` | 服务端或 Agent 执行异常，且尚未建立流式响应 | 记录响应和请求信息，按业务策略处理 |

SSE 建立前的 HTTP 错误通常返回：

```json
{"detail":"错误说明"}
```

SSE 建立后发生异常时，连接可能直接结束，不保证收到业务错误事件。接入方应单独处理网络、读取和解析异常；即使收到 EOF，也不能仅据此认定业务任务已成功。

聊天接口没有请求幂等键。连接中断后自动重放可能重复模型调用或工具操作，应按业务幂等策略决定是否重试。

### 7.3 长连接与部署

- HTTP 客户端的读取超时应关闭或设置为足够覆盖整个 Agent 运行；答题等待本身可长达 300 秒。
- 网关和反向代理需关闭响应缓冲，并设置足够的空闲超时，例如 Nginx 使用 `proxy_buffering off`。
- Compose 默认通过 Nginx 暴露 API。Nginx 读取 JWT `sub` 做普通哈希，将同一用户路由到同一 backend；验签由 backend 完成。不使用 `x-user-id` 分流，没有 `sub` 时轮询。
- 聊天运行状态和追问等待事件位于 backend 进程内存。自行部署多副本时需保持同一用户的请求路由一致；扩缩容、替换容器前应等待进行中的 SSE 结束。
- backend 默认放开 CORS 来源、方法、请求头及响应头读取。浏览器可携带短期 Bearer Token 调用；共享密钥仍只保存在可信后端。
- 对外部署使用 HTTPS，并按业务需要控制 API 网络入口。

---

## 8. 参考调用示例

### 8.1 curl：聊天、答题与下载

在可信后端环境中设置地址和通道凭据；每次业务请求前重新换取 Token：

```bash
BASE='http://localhost:7878'
CHANNEL='web_client'
SECRET='<jwt.channels.web_client.secret_key>'
USER_ID='demo-user'
SESSION_ID='018f0000-0000-7000-8000-000000000001'

get_token() {
  curl -sS --fail-with-body -X POST "$BASE/token" \
    --user "$CHANNEL:$SECRET" \
    --data-urlencode "username=$USER_ID" \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])'
}

# 1) 发起聊天；中文用户名已做 UTF-8 URL 编码。
TOKEN=$(get_token)
curl -N --fail-with-body -X POST "$BASE/chat" \
  -H "Authorization: Bearer $TOKEN" \
  -H "x-session-id: $SESSION_ID" \
  -H 'x-sender-name: %E5%BC%A0%E4%B8%89' \
  -H 'Accept: text/event-stream' \
  -F 'content=[{"text":"帮我制定部署计划，缺少的信息请向我提问"}]' \
  -F 'session_metadata={"sender_id":"u-123"}'
```

收到 `question` 后保持原连接打开，在另一个终端使用同样的变量及 `get_token` 定义，按实际题干提交答案。

```bash
TOKEN=$(get_token)
curl -sS --fail-with-body -X POST "$BASE/answer" \
  -H "Authorization: Bearer $TOKEN" \
  -H "x-session-id: $SESSION_ID" \
  --data-urlencode 'interaction_type=question' \
  --data-urlencode 'interaction_id=<原事件 context 中的 interaction_id>' \
  --data-urlencode 'answer=1. 本次部署使用哪个环境？ → {"choices":["测试环境"],"supplement":""}'
```

如果出现 `send_file`，使用事件中的实际路径下载：

```bash
TOKEN=$(get_token)
curl --fail-with-body --get "$BASE/files" \
  -H "Authorization: Bearer $TOKEN" \
  --data-urlencode 'path=outputs/report.pdf' \
  --output report.pdf
```

### 8.2 Python：完整追问闭环

下面的命令行示例演示了完整闭环：发起聊天、持续消费 SSE、解析所有问题字段、收集用户输入、签发新 JWT、通过第二个 HTTP 请求提交答案，然后继续读取原 SSE，直到 Agent 完成本轮回复。

先安装依赖：

```bash
pip install httpx httpx-sse pyjwt
```

保存为 `xpeech_question_demo.py`：

```python
import asyncio
import json
import os
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote

import httpx
import jwt
from httpx_sse import aconnect_sse


BASE_URL = os.getenv("XPEECH_BASE_URL", "http://localhost:7878").rstrip("/")
JWT_SECRET = os.environ["XPEECH_JWT_SECRET"]
JWT_KID = os.getenv("XPEECH_JWT_KID", "web_client")
USER_ID = "demo-user"
SESSION_ID = "018f0000-0000-7000-8000-000000000001"
SENDER_NAME = "张三"


def create_token() -> str:
    """每次 API 调用前签发新 Token，避免答题时复用过期 Token。"""
    return jwt.encode(
        {"exp": datetime.now(UTC) + timedelta(seconds=60), "sub": USER_ID},
        JWT_SECRET,
        algorithm="HS256",
        headers={"kid": JWT_KID},
    )


async def async_input(prompt: str) -> str:
    """避免同步 input() 阻塞 asyncio 事件循环。"""
    return (await asyncio.to_thread(input, prompt)).strip()


async def collect_question_answer(form: dict[str, Any]) -> str:
    lines = []
    for question_index, question in enumerate(form["questions"], start=1):
        print(f"\n{question['question']}")
        options = question["options"]
        for index, option in enumerate(options, start=1):
            print(f"  {index}. {option['label']}（{option['description']}）")
        while True:
            hint = "，多选用逗号分隔" if question.get("multi_select") else ""
            raw = await async_input(f"请选择序号{hint}，留空跳过: ")
            try:
                indexes = [int(item.strip()) for item in raw.split(",")] if raw else []
                if any(index < 1 or index > len(options) for index in indexes):
                    raise ValueError
                if len(indexes) > 1 and not question.get("multi_select"):
                    raise ValueError
            except ValueError:
                print("输入无效，请重新选择。")
                continue
            break
        choices = [options[index - 1]["label"] for index in indexes]
        supplement = await async_input("其他补充（选填）: ")
        if choices or supplement:
            answer = json.dumps(
                {"choices": choices, "supplement": supplement},
                ensure_ascii=False, separators=(",", ":"),
            )
            marker = f"{question_index}. "
            prompt = question["question"].replace("\r\n", "\n").replace("\r", "\n")
            prompt = prompt.replace("\n", "\n" + " " * len(marker))
            lines.append(f"{marker}{prompt} → {answer}")
    return "\n".join(lines) or "用户未填写答案。"


async def collect_execution_confirmation(prompt: dict[str, Any]) -> str:
    print(f"\n[{prompt.get('title', '执行确认')}]")
    if description := prompt.get("description"):
        print(description)
    if tool_name := prompt.get("tool_name"):
        print(f"工具：{tool_name}")
        print(json.dumps(prompt.get("arguments"), ensure_ascii=False, indent=2))
    while True:
        decision = (await async_input("确认执行？输入 confirm 或 cancel: ")).lower()
        if decision in {"confirm", "cancel"}:
            return decision
        print("请输入 confirm 或 cancel。")


async def submit_answer(answer: str, interaction_id: str, interaction_type: str) -> None:
    """使用新 JWT 和相同的用户、会话标识回答当前追问。"""
    headers = {
        "Authorization": f"Bearer {create_token()}",
        "x-session-id": SESSION_ID,
    }
    data = {"answer": answer, "interaction_id": interaction_id, "interaction_type": interaction_type}

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            f"{BASE_URL}/answer",
            headers=headers,
            data=data,
        )
        response.raise_for_status()
        result = response.json()

    if result.get("message") != "Answer received":
        raise RuntimeError(f"追问已超时或会话不匹配：{result}")
    print("答案已提交，等待 Agent 继续处理……\n")


async def run_chat(text: str) -> str:
    """发起聊天，在原 SSE 流打开时提交表单回答或执行决策。"""
    headers = {
        "Authorization": f"Bearer {create_token()}",
        "x-session-id": SESSION_ID,
        "x-sender-name": quote(SENDER_NAME, safe=""),
    }
    data = {
        "content": json.dumps([{"text": text}], ensure_ascii=False),
    }
    assistant_chunks: list[str] = []

    async with httpx.AsyncClient(timeout=None) as client:
        async with aconnect_sse(
            client,
            "POST",
            f"{BASE_URL}/chat",
            headers=headers,
            data=data,
        ) as source:
            source.response.raise_for_status()

            async for sse in source.aiter_sse():
                event = json.loads(sse.data)
                event_type = event["event"]
                context = event["context"]

                if event_type == "assistant":
                    assistant_chunks.append(context)
                    print(context, end="", flush=True)
                elif event_type == "assistant_end":
                    print()
                elif event_type == "thinking":
                    print(f"[思考] {context}", end="", flush=True)
                elif event_type == "thinking_end":
                    print()
                elif event_type == "question":
                    question = json.loads(context)
                    answer = await collect_question_answer(question)
                    # submit_answer 会新建 HTTP 连接；此时 /chat SSE 仍保持打开。
                    await submit_answer(answer, question["interaction_id"], event_type)
                elif event_type == "execution_confirmation":
                    prompt = json.loads(context)
                    decision = await collect_execution_confirmation(prompt)
                    await submit_answer(decision, prompt["interaction_id"], event_type)
                elif event_type == "send_file":
                    print(f"\n[文件] {context}")
                elif event_type == "command":
                    print(f"\n[命令]\n\n{json.loads(context)['content']}")
                elif event_type == "token_usage":
                    print(f"\n[统计] {json.loads(context)}")
                elif event_type == "tool_call":
                    for call in json.loads(context):
                        print(f"\n[工具调用] {call['tool_call_id']} {call['name']}: {call['arguments']}")
                elif event_type == "tool_call_result":
                    tool_result = json.loads(context)
                    print(
                        f"\n[工具结果] {tool_result['tool_call_id']} {tool_result['name']} "
                        f"success={tool_result['success']} "
                        f"({tool_result['duration_seconds']:.2f}s): {tool_result['result']}"
                    )

    return "".join(assistant_chunks)


async def main() -> None:
    final_text = await run_chat("帮我制定部署计划，缺少的信息请向我提问")
    print(f"\n完整助手输出：\n{final_text}")


if __name__ == "__main__":
    asyncio.run(main())
```

运行：

```bash
export XPEECH_BASE_URL="http://localhost:7878"
export XPEECH_JWT_SECRET="<conf.toml 中的 jwt.channels.web_client.secret_key>"
export XPEECH_JWT_KID="web_client"
python xpeech_question_demo.py
```

示例通过终端收集答复。生产环境可按第 5.3 节的方式将交互转发给前端，等待答复期间继续读取 SSE。

---

## 9. 飞书定时任务

定时任务由内置飞书渠道管理。到期后渠道调用标准 `/chat_sync`，再直接发送执行结果。
后端不再提供后台消息领取接口。飞书内部任务管理接口及部署方式见 [README](../README.md#飞书定时任务)。

---

## 10. 接口清单速查

| 方法 | 路径 | 认证 | 说明 |
| --- | --- | --- | --- |
| GET | `/health` | 无 | 健康检查，纯文本 `ok` |
| GET | `/docs`、`/redoc`、`/openapi.json` | 无 | API 文档 |
| POST | `/token` | HTTP Basic 通道名与通道密钥 | 表单 `username` 指定用户，换取短期 JWT |
| POST | `/chat` | 通道 JWT，含用户 `sub` | 发送消息并返回 SSE 事件流 |
| POST | `/chat_sync` | 通道 JWT，含用户 `sub` | 非交互执行，每次由调用方传入新的 `x-session-id`，一次性返回合并后的事件列表，不占会话并发锁 |
| POST | `/answer` | 通道 JWT，含同一用户 `sub` | 提交追问答案或执行决策 |
| POST | `/chat/stop` | 通道 JWT，含同一用户 `sub` | 停止指定会话的 SSE 生成，回收大模型并发名额 |
| GET | `/chat/status` | 通道 JWT，含同一用户 `sub` | 查询指定会话是否仍被请求占用 |
| GET | `/files?path=...` | 通道 JWT，含同一用户 `sub` | 下载用户工作区文件 |

接入前确认：JWT `kid/sub/exp` 与配置匹配，用户和会话在聊天、答题过程中保持一致；正确拼接 SSE 分片并读取至 EOF；答题使用独立请求，原流保持打开；文件路径经 URL 编码传递；代理关闭缓冲且超时足够；同一会话串行发送，不无条件重放中断的聊天请求。
