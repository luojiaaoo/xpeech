# Xpeech 详细文档

本文档面向开发者、部署人员和接入方，集中说明 Xpeech 的配置、部署、接口、工具、安全机制与开发细节。项目概览和快速入口见 [README](README.md)。

Xpeech 是一个基于 FastAPI 的 Agent 服务。它提供一个 `/chat` 接口，可以接收文本、图片和文件，调用大模型生成流式回复，并在需要时调用工具完成任务。

## 功能

- 提供 HTTP API 和 SSE 流式响应
- 支持文本、图片和文件输入
- 支持多轮会话和独立工作区
- 使用 OpenAI 原生 SDK 接入 OpenAI 兼容的大模型服务
- 支持内置工具
- 支持通过 MCP Server 扩展 Agent 工具
- 支持飞书消息桥接
- 支持飞书一次性和周期后台定时 Agent 任务
- 使用 `conf.toml` 统一管理应用配置和密钥
- YAML 格式存储会话历史，可读性更好
- 自动历史消息压缩，按 token 预算保留完整的近期回合
- 内置记忆系统，自动总结和保存关键信息
- 支持视频输入
- Token 上下文使用率与本轮输入、输出、总消耗统计，网页端按整数、`k`、`m` 分档显示，未返回的用量按 `0` 累计
- 丰富的内置工具集：文件读写、Shell 执行、Web 搜索与网页抓取、HTML 预览、Office 文档读取、文件发送、向用户提问

## 安装

需要 Python 3.12+ 和 uv。项目依赖通过 `uv sync` 安装：

```bash
uv sync
```

Shell 工具和 stdio MCP 只支持 Linux，并依赖 bubblewrap 沙盒。Debian/Ubuntu 可这样安装：

```bash
sudo apt-get install bubblewrap slirp4netns
```

Shell 沙盒按用户工作区复用：首次调用时创建，同一用户的不同会话共享沙盒中的 `/tmp`、网络和后台进程。
同一用户的多个 shell 命令可在同一沙盒内并发执行，输出、超时和取消按请求独立处理。
每次命令使用独立 bash，并从工作区目录开始执行。正在运行或等待沙盒启动的请求会保持沙盒存活；最后一个请求结束后，
连续空闲达到 `tool.shell.sandbox_idle_timeout_seconds`（默认 600 秒，即 10 分钟）便自动销毁沙盒及其后台进程。
之后再次调用会创建新沙盒，工作区和 `/tmp` 文件仍然保留。`/tmp` 映射到 `cache/tmp/<user_id>`，同一用户的文件工具也可通过 `/tmp` 路径访问；缓存不做宿主机磁盘映射。
Docker 每 20 分钟按 `docker/cleanup_cache.py` 中的 `CLEANUP_RULES` 清理缓存。规则按顶层目录名匹配，保留期按文件修改时间计算。
清理任务默认同时处理两个独立目录，`MAX_CONCURRENCY` 控制并发上限。
规则目录内的普通文件和目录均按清理前的修改时间判断是否过期。过期文件直接删除，过期空目录从内到外删除。
沙盒、后台工具结果和 MCP 的保留期为 24 小时。沙盒 `tmp` 和 `tmp/<user_id>` 两层目录始终保留。
飞书普通附件存放在 `feishu-attachments/<user_id>`。普通附件、文件夹归档和引用附件的保留期为 1 小时。
缓存根目录下的文件和未匹配规则的目录直接删除。
服务关闭时也会清理所有 shell 沙盒。沙盒异常退出后会重新创建。

可在 `conf.toml` 中调整空闲回收时间，修改后重启服务生效：

```toml
[tool.shell]
sandbox_idle_timeout_seconds = 600
```

Shell 危险命令检查还需要安装 [dcg](https://gitee.com/luojiaaoo/destructive_command_guard/releases/tag/v0.16.0)
并加入 backend 的 `PATH`。Docker 镜像已包含 dcg，无需额外安装。

提前安装内置技能依赖：

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

npm config set registry https://registry.npmmirror.com/
```

## 配置

从模板创建本地配置：

```bash
cp conf.toml.example conf.toml
```

应用配置统一从 `conf.toml` 读取，不读取环境变量或 `.env`。`.env` 仅用于解析
Compose 参数，模板中包含项目名、数据库初始化参数和可选的服务端口配置。

内部服务互信与各通道认证使用彼此隔离的短期 JWT。先分别生成三个不同的密钥：

```bash
# 连续运行三次，分别保存输出
uv run python -c "import secrets; print(secrets.token_hex(32))"
```

```toml
[jwt]
# 仅供 backend、飞书任务 API、Web 统计代理等内部服务互信
secret_key = "replace-with-an-internal-random-value"
algorithm = "HS256"
access_token_expire_seconds = 60

[jwt.channels.web_client]
secret_key = "replace-with-a-different-web-random-value"

[jwt.channels.feishu]
secret_key = "replace-with-a-different-feishu-random-value"
```

三组密钥至少 32 个字符、必须互不相同；算法和有效期在 `[jwt]` 下统一配置，
默认 HS256、60 秒，有效期最长 60 秒。Compose 中的服务读取同一份 `conf.toml`，使用各自的密钥。
内部 token 不携带 `kid`，直接使用 `secret_key` 验签。channel token 的 header
使用 `kid` 从 `jwt.channels` 选择同名通道的 `secret_key`，包括 `web_client` 和 `feishu`。
聊天、追问、文件、技能接口必须使用同时带 channel `kid` 和用户 `sub` 的 JWT；
对外接口忽略 `x-user-id` 请求头；
`/statistics` 及其子接口、飞书任务管理 API 使用内部 JWT，通过 `jwt.secret_key` 验签。
飞书任务管理 API 还要求 `aud=xpeech:feishu-schedule` 和用户 `sub`，仅从验签后的 `sub` 读取用户 ID。

自定义系统接入可在 `jwt.channels` 下配置独立通道，通道名就是 JWT header 的 `kid`：

```toml
[jwt.channels.crm]
secret_key = "replace-with-a-distinct-crm-secret-of-at-least-32-characters"
```

所有通道密钥至少 32 个字符，必须与内部密钥及其他通道密钥互不相同；通道名不能使用
`internal`。所有通道使用统一的 JWT 算法和有效期，支持业务接口，
也可通过 `/token` 使用通道名和对应密钥获取令牌；统计接口和内部接口使用内部 JWT。
通道名就是 JWT header 的 `kid`，由服务端 `jwt.channels` 配置确定，JWT payload 或会话元数据不授予任何权限。
鉴权后的通道名以必填字符串显式传递到 Runner、技能加载、提示词构建、工具注册和执行，供资源过滤表达式及工具上下文使用。
飞书定时任务通过带 `feishu` 通道的用户 JWT 调用 `/chat_sync`，执行时的通道同样为 `feishu`。
`ToolExecutor.execute` 和 `execute_one` 的 `channel` 默认均为 `None`。聊天工具调用显式传入通道，记忆整理直接调用 `execute`，使用默认值。

Skill 的 YAML frontmatter 和 MCP 配置都支持 `filter` 过滤表达式。配置了 `filter` 的资源仅在表达式
求值为真时展示或注册；省略 `filter` 的资源是公共资源，一律可见。同一条件作用于内建技能、
用户工作区技能（含 `always` 技能）、技能列表 API，以及 MCP 状态、用途和工具注册；未匹配的 MCP 不会发起连接。
过滤控制资源加载，不是工作区文件的访问控制。同一 `user_id` 的工作区和历史仍然共享；需要系统间数据隔离时应使用独立的用户 ID。
同步聊天、定时任务与交互聊天使用相同的工具和技能注册规则，均保留通道和资源过滤条件。

表达式是 Python 布尔表达式的极小子集，用 `and` / `or` / `not` 和括号组合三个内置短名函数：

- `channel("crm", ...)`：当前通道的名称（JWT `kid`）等于任一参数时为真，区分大小写精确匹配。
- `user_id("alice", "bob", ...)`：当前已鉴权用户 ID 等于任一参数时为真，区分大小写精确匹配，不匹配前缀或通配符，使用与工作区隔离相同的用户 ID（对外请求为 JWT `sub`）。
- `org("公司/研发/", ...)`：用户组织字符串以任一参数为前缀时为真，区分大小写按字面匹配，不解析通配符或自动补充分隔符。例如组织 `公司/研发/平台` 匹配 `org("公司/研发/")`，不匹配 `org("公司/销售/")`。

参数是非空字符串字面量，支持中文，不能有首尾空白；用户 ID、通道或组织未知（含查询失败）时对应函数为假。
表达式最长 1024 个字符。无需给 Skill 名称增加特殊前缀。例如：

```yaml
---
name: crm-report
description: CRM 报表助手
filter: channel("crm") or org("公司/研发/", "公司/平台/") or user_id("alice", "bob")
---
```

```toml
[tool.mcp_servers.crm-api]
transport = "streamable-http"
url = "https://crm.example.com/mcp"
filter = 'channel("crm") and not org("公司/销售/")'
```

表达式经 `ast.parse` 解析后按严格节点白名单校验，再由服务端自行解释求值，不使用 `eval`/`exec`：
只允许 `and` / `or` / `not`、布尔常量和上述函数调用；属性访问、下标、lambda、推导式、f-string
等节点一律拒绝，无法执行任意代码或接触 Python 对象模型。旧的 `channel_tag`、`channel_tags`、
`organization_prefixes` 概念已移除：通道一律按名称（`kid`）匹配，资源条件统一写 `filter`。

`org()` 依赖 `[extra_user_info]` 配置的组织查询命令：

```toml
[extra_user_info]
command_extra_user_info_template = "curl --fail --silent 'https://directory.example/userinfo?user_id=${user_id}'"
user_organization_claim = ".organization"
session_metadata_claims = { department = ".department", employee_number = ".employee_number | tostring" }
timeout = 10.0
```

查询命令在服务端执行，必须包含 `${user_id}` 或 `$user_id`，使用已鉴权的用户 ID，不经过 shell。
命令输出 UTF-8 JSON，`user_organization_claim` 通过 jq 提取组织字符串。
`session_metadata_claims` 是“元数据字段名 → jq 表达式”的字典，默认 `{}`。
渠道转发消息时，按已鉴权用户 ID 提取这些字段并合并到 `session_metadata`，同名字段以渠道服务端提取值为准。
飞书与 Web 渠道的 HTTP、WebSocket 聊天入口执行注入，查询结果与组织、OAuth2 用户名提取共用缓存。
表达式必须返回唯一的字符串，数字可使用 `tostring` 转换，空字符串会保留。配置了映射时必须配置查询命令。
命令以非零状态退出时，本次不注入这些字段，也不转发客户端提供的同名字段；其他查询错误或字段提取失败仍会终止转发。
每次创建 Runner 时先获取组织，同一结果用于技能提示词和 MCP 注册；`GET /skills` 也先获取当前用户的组织。
命令的成功 JSON 结果在 Redis 中按命令配置和用户 ID 共享缓存 1 小时，同一用户的并发查询合并，
技能列表、Runner、MCP 和 Web 通道校验共用缓存；失败和超时不缓存。
组织不从 JWT 额外字段、渠道配置或会话元数据读取，也不跨用户复用。
未配置查询命令、命令失败、超时（默认 10 秒）或输出为空时，用户组织视为未知，`org()` 不匹配任何前缀，
此时只有不依赖 `org()` 的过滤器和未配置 `filter` 的公共资源可见。

`ask_user_question` 的用法由工具说明和参数定义提供。非交互模式下该工具及 `ask-user-question` 自定义技能仍然可见，
调用时如需等待用户回答，执行器立即返回工具错误，不发送表单。

## 模型与 token 计数

聊天通过 OpenAI 原生 `AsyncOpenAI` SDK 调用 `llm.api_base`，`llm.default_model` 直接填写上游服务接受的模型名，
不添加提供商前缀。SDK 负责 Bearer 认证，不再手工重复注入 Authorization 请求头。

Xpeech 向模型网关发送 `X-Model-Affinity-Id` 请求头，值为从 `user_id` 和 `session_id` 派生的稳定 UUIDv5。
同一会话的多轮对话、工具调用后的续答、记忆整理和上下文压缩共用该值。不同用户即使使用相同的
飞书默认会话 ID，也会得到不同的值。
使用 New API 时，开启渠道亲和性，将 [示例规则](examples/new-api-channel-affinity.json) 追加到已有规则列表。
该规则优先读取 `X-Model-Affinity-Id`，缺失时依次尝试 ZCode 的 `X-Session-Id` 和请求体的
`prompt_cache_key`，按模型和分组优先复用渠道 1 小时。
如果上游按账号隔离缓存，建议每个账号单独建渠道，避免同一渠道内轮换不同账号的密钥。

所有上下文 token 计数都由独立的 vLLM render 服务完成，包括系统提示词、历史消息、工具 schema、图片和视频。
后端将完整 OpenAI 聊天请求发送到 `POST /tokenize`，由 vLLM 使用与实际模型一致的聊天模板和多模态预处理返回
`count`；没有本地 tokenizer、字符估算或视频时长折算，也没有服务不可用时的估算降级。
分项展示会对各块分别发起计数，因此各块都包含该次独立聊天模板渲染的固定开销。
系统提示词、工具定义等缺少用户消息的计数请求会附加一条空用户消息，满足聊天模板要求。

```toml
[llm]
api_key = "xxxxxxxx"
api_base = "https://llm.example.com/v1"
default_model = "your-model-name"

[llm.tokenizer]
api_base = "http://vllm-tokenizer:8000"
model = "Qwen/Qwen3.8-27B"
timeout = 120.0
```

`llm.tokenizer.model` 必须与 vLLM 服务加载并暴露的模型名一致。需要让计数对应实际上下文时，vLLM 的模型、tokenizer、
聊天模板和多模态预处理配置也应与推理服务一致。`llm.tokenizer.timeout` 是单次计数请求的超时秒数，包含多模态处理。
Compose 中的 `vllm-tokenizer` 在容器启动时先安装 ModelScope，再通过魔搭下载模型文件。
模型缓存持久化到 `data/modelscope`。当前镜像的 `/tokenize` 对 Qwen 聊天请求默认不按模型上下文长度截断。
backend 等待其健康检查通过后启动。
切换 tokenizer 模型时，将 `.env` 中的 `VLLM_TOKENIZER_MODEL` 和 `conf.toml` 中的
`llm.tokenizer.model` 设为同一个魔搭模型 ID。本地直接运行 backend 时，将 `llm.tokenizer.api_base`
改为可访问的独立 vLLM 地址。

## 启动

按需在独立终端启动各服务：

```bash
# API 服务
uv run -m xpeech api --token_manager_url http://127.0.0.1:7884

# Web 客户端（依赖 API 服务）
uv run -m xpeech web_client

# 飞书渠道（包含任务管理 API 和调度器；单实例）
uv run -m xpeech feishu

# Lark 令牌管理
uv run -m xpeech token_manager

# MCP OAuth2 令牌管理（单实例）
uv run -m xpeech mcp_token_manager
```

默认访问地址：

- API：`http://localhost:7878`
- Web 客户端：`http://localhost:7939`
- Swagger UI：`http://localhost:7878/docs`
- ReDoc：`http://localhost:7878/redoc`

Swagger UI、ReDoc 及 `/openapi.json` 可直接访问。在
Swagger UI 右上角点击 `Authorize`：`client_id` 填写 channel（如 `web_client` 或 `feishu`），
`client_secret` 填写对应的 `jwt.channels.<channel>.secret_key`，
`Client credentials location` 保持 `Authorization header`；`username` 和 `password` 留空。
Swagger 会调用 `/token` 校验密钥并签发带 channel `kid`、有效期
由 `jwt.access_token_expire_seconds` 决定的 JWT，后续调试请求会自动携带该令牌。部署时必须使用 HTTPS，避免共享密钥在
传输过程中泄露。

飞书桥接会从配置中读取：

- `feishu.app_id`：飞书应用 ID
- `feishu.app_secret`：飞书应用密钥
- `feishu.output_mode`：`detailed`（默认）单独显示思考、工具详情和流式回复。`brief` 将思考摘要、回复摘要、工具名称、参数预览和状态按顺序汇总到一张默认折叠的工具卡，隐藏工具结果，本轮正常结束时为最后一段正文新建回复卡，再发送词元统计。

Docker 镜像基于 Gitee 仓库 `https://gitee.com/luojiaaoo/lark-cli` 的 `v1.0.101` 标签构建
`lark-cli` 和非阻塞的 `/usr/local/bin/lark-cli-auth`。
独立的 `lark-token-manager` 服务负责设备授权、令牌加密存储和周期刷新。
`lark-cli` 通过内部接口取得当前 Xpeech 用户的短期令牌。
`app_id` 会编入 CLI，修改后需要重建 backend 镜像。授权用的 `app_secret` 由服务在运行时读取，
修改后重建相关容器即可。
backend 通过环境变量 `XPEECH_TOKEN_MANAGER_URL` 获取 lark-token-manager 的内部地址。

backend 为每条 Shell 命令注入 `SHELL_USER_JWT`。
`lark-cli` 和 `lark-cli-auth` 将它原样放入 Bearer 认证头，直接调用 lark-token-manager。
其全部 `/v1/*` 接口独立校验签名、有效期和 `aud=xpeech:shell-user`，仅从通过验签的 `sub`
提取用户 ID。调用方无需传 `user_id`，请求体、查询参数和 `x-user-id` 请求头中的身份信息均忽略。
缺少有效令牌返回 401。`/health` 仍可匿名访问。
沙盒就绪后，每条 Shell 命令执行前单独签发 JWT，有效期固定为 2 小时，最大范围兜住 nohup 式命令。
令牌过期后需在新命令中调用托管的飞书 CLI。已发起的设备授权由令牌服务继续处理，用户可以稍后确认。
聊天命令 `/feishu-auth` 按已认证用户签发同类型的短期令牌，
有效期由 `jwt.access_token_expire_seconds` 决定。升级时需一起重建 backend 和 lark-token-manager。

修改 CLI 后需重新构建 Docker 镜像才能生效。

首次执行需要用户身份的命令时，Credential Provider 会立即返回 `authorization_required` 和授权 URL，
不会阻塞命令。也可以先执行 `lark-cli-auth login --scope "<本次任务所需 scope>"` 或
`lark-cli-auth login --domain calendar,task` 获取链接。即使本地令牌记录覆盖所请求的权限，
`login` 也会返回设备授权链接。同一组权限已有待确认且未过期的链接时复用该链接。
`login` 至少需要一个非空的
`--scope` 或 `--domain`，两者可以组合。用户在浏览器完成设备授权后重跑原命令，
lark-token-manager 会按已认证的 Xpeech 用户 ID 绑定飞书用户。令牌数据库持久化在 `data/lark-token-manager`，
后台任务每分钟扫描并在过期前刷新，refresh token 按单次轮换原子保存。
飞书授权使用设备码流程，无需配置 `redirect_uri` 或暴露 callback 端口。lark-token-manager 使用飞书
返回的 device code 有效期在后台轮询。lark-token-manager 的接口仅在 Xpeech 内部网络提供。
访问令牌在剩余有效期不超过 15 分钟时尝试刷新，manager 每 60 秒扫描一次，这两项无需配置。
refresh token 的有效期以飞书返回值为准，缺少有效值时按 7 天计算。

业务命令首次触发透明授权时只建立 `offline_access`；业务权限必须通过
`lark-cli-auth login` 显式传入本次任务所需的 `--scope` 或 `--domain`。
需要增加权限时可单独执行 `lark-cli-auth`，`--scope` 可以重复，
也可以用逗号或空格一次传入多个 scope；`--domain` 使用原生 lark-cli 的业务域目录，
可传逗号/空格分隔的多个域或 `all`；已有授权范围由飞书授权服务维护：

```bash
lark-cli-auth login --scope docs:doc:readonly --scope drive:drive:readonly
lark-cli-auth login --scope "docs:doc:readonly,drive:drive:readonly"
lark-cli-auth login --domain calendar,task
```

需要修改监听地址、端口或后端地址时，可通过对应命令的 `--help` 查看参数。

## 快速部署平台

如果需要通过可视化界面快速部署和集中管理一个或多个 Xpeech 实例，可以使用
[Xpeech Deck](https://github.com/luojiaaoo/xpeech-deck)。它会为每个实例维护独立的 Xpeech Git
工作树和 Docker Compose 环境，并提供：

- 创建 Xpeech 实例，自动更新并在远程分支、标签和近期提交之间切换版本
- 在线配置 Backend / Web Client 端口、`conf.toml` 和自定义内置技能
- 执行 Up、Start、Stop、Restart、Down 和 PS 等常用 Docker Compose 操作
- 检查和拉取 Xpeech 所需镜像，通过 System Console 查看命令及执行结果

![Xpeech Deck 多实例管理平台](screenshot/PixPin_2026-08-25_10-40-18.jpg)

Xpeech Deck 是自托管平台，需要与 Docker 和所有受管 Xpeech 实例运行在同一台机器上。
安装、配置和访问方式请参阅 [Xpeech Deck 使用说明](https://github.com/luojiaaoo/xpeech-deck#readme)。

## 项目结构

配套服务和接入渠道统一放在 `xpeech/subapp/`，Agent 核心仍位于 `xpeech/agent/`：

```text
xpeech/
├── agent/                   # Agent、工具、后端 API 和共享 HTTP 协议/客户端
├── subapp/
│   ├── channel/             # 飞书、Web 客户端和共享通道逻辑
│   └── lark_token_manager/  # Lark 设备授权与令牌管理
├── config/
├── provider/
└── utils/
```

依赖方向为 `subapp → 核心`；`agent`、`config`、`provider`、`utils` 等核心代码不导入
`subapp`。调度工具、共享协议和 HTTP 客户端统一位于 `agent/tools/schedule/`，
飞书任务管理、调度与结果投递位于 `subapp/channel/feishu/`，执行复用 `/chat_sync`。
所有服务统一使用 `uv run -m xpeech <服务名>` 启动。API 服务必须传入 `--token_manager_url`。
Compose 已配置相同入口。

## Docker Compose 部署

Compose 会启动以下容器：

- `vllm-tokenizer`：独立 CPU vLLM render 服务，负责全部上下文 token 计数
- `lark-token-manager`：飞书用户令牌管理服务
- `mcp-token-manager`：按用户和 MCP 服务管理 OAuth2 授权与令牌，`MCP_TOKEN_MANAGER_PORT` 设置宿主机端口（默认 `7884`），Compose 通过 backend 启动参数 `--token_manager_url http://mcp-token-manager:7884` 指定内网地址
- `backend`：Xpeech API、Agent 和工具执行服务，默认启动 8 个副本
- `nginx`：统一提供 Web、后端 API 和 MCP 授权回调入口，按 JWT `sub` 将同一用户稳定分配到同一 backend
- `feishu`：单实例飞书长连接、任务管理和调度服务，通过 Docker 内网访问后端
- `web_client`：Web 客户端及认证代理，默认暴露在 `http://localhost:7939`

Nginx 使用普通 `hash $user_id` 直接选择 DNS 解析出的副本。这里不能使用
`consistent`：所有副本共用 `backend:8080` 名称时，它仍会在这些 IP 间轮询，
导致 `/chat` 和 `/answer` 落到不同进程，无法唤醒等待中的问答。
等待答案的状态保存在进程内存中；扩缩容或重建 backend 可能改变用户分配，
应在进行中的对话结束后操作。

先准备配置和环境变量：

```bash
cp conf.toml.example conf.toml
cp .env.example .env
```

填写 `conf.toml` 中的 `llm.api_key`、三组 JWT 密钥和 `feishu.app_secret`，
并确认 `feishu.app_id` 等普通配置正确，然后构建并启动：

```bash
docker compose up -d --build
```

镜像内置 `build-essential`（GCC、G++、Make 和 C/C++ 开发头文件），可在容器及 Shell 沙盒中编译、运行 C/C++ 代码。
镜像内置 Go 工具链，Shell 沙盒可交叉编译 Windows x64 和 Linux x64 的纯 Go 程序。在含 `go.mod` 的项目目录中执行：

```bash
mkdir -p dist
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -trimpath -o dist/app-windows-amd64.exe .
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -o dist/app-linux-amd64 .
```

`x64` 对应 Go 的 `amd64`。这些命令关闭 CGO；跨平台构建依赖 CGO 的项目时，还需目标平台的 C 工具链及相关库。
Go 模块默认通过 `goproxy.cn` 下载，可在 `assets/sandbox-home/.config/go/env` 调整代理。

镜像内置 TShark，Shell 沙盒共享其程序、协议库和只读系统配置，可使用 `tshark -n -r data.cap` 离线分析 CAP、PCAP、PCAPNG 报文，或通过 `-T json` 导出解析结果。
镜像内置 LibreOffice Writer、Calc、Impress 和 Draw，沙盒共享只读系统配置，支持使用 `libreoffice --headless --convert-to pdf --outdir output document.docx` 无界面转换文档。
内置 [office 技能](xpeech/agent/skills/buildin/office/SKILL.md) 说明了如何按需加载 Office Python 库、生成和编辑 PPTX、DOCX、XLSX，以及在 Shell 沙盒中运行技能脚本转换格式、重算公式或渲染页面。渲染后用 `read_image` 查看图片。
镜像通过 apt 安装常用字体：Noto CJK（黑体、宋体，含常规和粗体）、文泉驿微米黑、DejaVu、
文鼎楷体（AR PL UKai）、Liberation 2 和 Noto Color Emoji。
构建时会刷新字体缓存并检查中文字体可用。Shell 沙盒以只读方式共享系统字体、Fontconfig 配置与字体缓存。
旧镜像需要重新构建并重建 backend：

```bash
docker compose up -d --build --no-deps --force-recreate backend
```

`backend` 的沙盒需要 `SYS_ADMIN`（命名空间和挂载）、`NET_ADMIN`（TAP 网卡和
loopback 配置）以及 `/dev/net/tun` 设备映射，Compose 已配置。如果旧容器运行 Shell 时出现
`ioctl(TUNSETIFF): Operation not permitted`，
更新 Compose 配置后执行以下命令，使权限变更生效（仅 restart 不会更新容器权限，无需重建镜像）：

```bash
docker compose up -d --no-deps --force-recreate backend
```

如果已有 `sent tapfd` / `received tapfd`，仍出现
`bwrap: loopback: Failed RTM_NEWADDR: No child processes`，这是 bwrap 与 slirp4netns
初始化 loopback 的时序冲突。启动器已增加同步等待，需要重新构建镜像才能应用代码修复：

```bash
docker compose up -d --build --no-deps --force-recreate backend
```

### HTTP 与 HTTPS

在 `.env` 中设置 `PUBLIC_PROTOCOL=http`（默认）或 `PUBLIC_PROTOCOL=https`。三个入口由同一个 Nginx 提供，切换协议时沿用原端口。

| 入口 | 宿主机端口变量 | 默认端口 | HTTPS 地址示例 |
| --- | --- | --- | --- |
| Web 客户端 | `WEB_CLIENT_PORT` | 7939 | `https://chat.example.com:7939` |
| 后端 API | `BACKEND_PORT` | 7878 | `https://api.example.com:7878` |
| MCP OAuth2 回调 | `MCP_TOKEN_MANAGER_PORT` | 7884 | `https://mcp.example.com:7884/mcp/oauth2/callback` |

在 `PUBLIC_PROTOCOL=https` 模式下，Web 客户端入口会用 `307` 将收到的 HTTP 请求重定向到 HTTPS，保留请求方法、域名、显式端口、路径和查询参数。例如，`http://chat.example.com:7939/login?next=%2F` 会跳转到 `https://chat.example.com:7939/login?next=%2F`。

HTTPS 模式下，将 PEM 编码的证书链和私钥放在 `data/tls/`。证书文件先放站点证书，再按顺序附上中间证书。在 `.env` 中分别指定两个文件名，包含扩展名。文件名可用英文字母、数字、点、下划线和连字符。

```dotenv
PUBLIC_PROTOCOL=https
TLS_CERT_FILE=example.com.crt
TLS_KEY_FILE=example.com.key
```

Nginx 只读挂载此目录，三个端口共用一张证书，证书须覆盖实际使用的域名或 IP。证书由部署方签发和续期，原文件名续期后执行 `docker compose exec nginx nginx -s reload`。修改 `TLS_CERT_FILE` 或 `TLS_KEY_FILE` 后执行 `docker compose up -d --force-recreate nginx`。
Web 和 API 建议使用不同域名，因为浏览器按主机名共享 Cookie，API 上的网页预览可运行工作区中的 HTML。Web 登录在 HTTPS 下自动设置 `Secure` Cookie。

切换协议时同步更新 `conf.toml` 中的对外地址。以下示例使用表中的域名和默认端口：

```toml
[tool.browser_preview]
browser_preview_base_url = "https://api.example.com:7878/browser_preview"

[tool.mcp]
token_manager_callback_url = "https://mcp.example.com:7884/mcp/oauth2/callback"
token_manager_callback_public = false
```

Web 授权码登录省略 `redirect_uri` 时按访问地址生成回调，例如 `https://chat.example.com:7939/api/auth/oauth2/callback`。显式配置时请同步更新该值，并在授权服务商处登记完整地址。MCP 回调可从公网访问时将 `token_manager_callback_public` 设为 `true`。自定义回调路径时只需修改 `token_manager_callback_url` 并更新授权服务商的登记地址。

Web、飞书和 Nginx 健康检查通过 Docker 内网的 `http://nginx:8080` 访问后端。backend 通过内网地址 `http://mcp-token-manager:7884` 查找和更新令牌。Nginx 将 MCP 对外端口的请求转发给令牌服务。令牌查询和更新接口要求有效的内部 JWT。浏览器通过 GET 访问 `token_manager_callback_url` 指定的回调地址。

首次升级执行 `docker compose up -d --build`，之后仅切换协议时执行 `docker compose up -d --force-recreate nginx`。同时修改了 `conf.toml` 时还需重建读取配置的服务。

可通过 `BACKEND_REPLICAS` 修改后端副本数，或覆盖宿主机端口：

```bash
BACKEND_REPLICAS=8 BACKEND_PORT=8080 WEB_CLIENT_PORT=8081 docker compose up -d --build
```

Nginx 仅按 JWT `sub` 做普通哈希分流；没有 `sub` 时正常轮询，不使用 `x-user-id` 参与路由。
JWT 验签由 backend 负责。
`/chat`、`/answer`、文件和技能请求必须使用用户 JWT，且 `sub` 保持一致；对外接口忽略 `x-user-id` 请求头。
backend 直接访问飞书任务管理 API，用内部用户 JWT 的 `sub` 传递用户身份。升级时需一起更新 backend 和 feishu。
调整副本数或替换 backend 容器可能改变用户的映射，操作前应先等待
正在进行的 SSE 会话结束。

查看运行状态和日志：

```bash
docker compose ps
docker compose logs -f lark-token-manager backend nginx feishu web_client
```

持久化数据统一映射到宿主机
的 `./data/` 目录，其中包含 `session`、`workspace_base` 和
`browser_preview`；共享 PostgreSQL 数据保存在 `postgres`，Web 对话事件历史保存在
`web_client/session_history`，缓存目录不做宿主机磁盘映射。`conf.toml` 以只读方式挂载，
应用直接读取其中的连接配置；`.env` 用于 Compose 的变量插值。普通运行时配置修改后重建容器
即可生效。修改 `feishu.app_id` 或升级 lark-cli 时，需要增加 `--build` 重建 backend 镜像：

```bash
docker compose up -d --force-recreate lark-token-manager mcp-token-manager backend nginx feishu web_client

# lark-cli 构建配置发生变化时
docker compose up -d --build --force-recreate backend
```

飞书进程内管理和持久化定时任务。backend 的飞书通道工具通过内部 JWT 调用飞书任务 API，
到期后由飞书携带用户 JWT 请求网关的 `/chat_sync`，并将结果直接发送到创建者的飞书私聊。
任务保存在 PostgreSQL 的 `feishu_scheduled_jobs` 表，飞书进程必须保持单实例、单 worker。

本地启动 API 可通过 `--feishu-url` 指定飞书管理地址，默认 `http://127.0.0.1:8090`；
飞书通过 `--host`、`--port` 配置内部监听地址，通过 `--chat-url` 配置后端网关地址，默认
`http://127.0.0.1:7878`。Compose 不向宿主机开放飞书管理端口，也不要求飞书启动时等待后端就绪。

执行超时为 1 小时，不自动重试执行；执行失败会尝试发送失败提示。结果直接投递，不提供持久化补发；
发送失败会记录日志。取消任务只阻止后续触发，已经开始的任务继续完成。

从旧部署切换：先执行 `docker compose stop scheduler` 停止旧服务，再部署新代码并执行
`docker compose up -d --build --remove-orphans`。旧任务不会迁移，需要重新创建。
确认旧服务停止后，可在配置的数据库内执行 `DROP TABLE IF EXISTS apscheduler_jobs;` 清理旧表；
应用启动不会读取、迁移或自动删除旧表。

## 提示词与上下文

系统提示词保留平台规则、工具使用指导、安全边界，以及全局和渠道配置的自定义指令。
`system_identity_prompt` 提供身份部分，渠道配置非空时覆盖全局配置，均为空时使用默认身份。
交互聊天和后台执行都将身份、工作区路径、`AGENTS.md`、`SOUL.md`、`USER.md`、`TOOLS.md`、长期记忆、
技能目录及 `always` 技能正文合入首条 `system` 消息。其正文以 `<system>` 包裹，
内部用 `<rules>`、`<instructions>`、`<policy>`、`<identity>`、`<workspace_instructions>`、`<memory_context>`
及 `<skills_context>` 分段。随后是聊天历史和本轮用户请求。
`memory/HISTORY.md` 摘录、备忘录目录及非交互模式提示分别放在 `<history>`、`<memos>` 和 `<execution_mode>` 中，
再用一对 `<system-reminder>` 标签包裹，作为一条独立的 `user` 消息紧挨着放在最新用户请求之前。
摘录去除末尾空白后保留最后 4 行，并提示先用 `list_sessions` 查找对应会话，再用 `read_session` 分页读取具体对话或后台执行记录。
身份、工作区路径、四个初始化文件及运行时提醒在词元统计中汇总为“用户上下文”。

每轮重新读取这些内容，同一轮的工具调用复用本轮提醒。执行中收到用户补充消息时，提醒移到最新补充消息之前。技能通过 `read_skill` 按技能列表中的名称加载，首行给出技能目录，随后一次返回去除 YAML frontmatter 的完整正文；`always` 技能注入使用同一格式，保留解析相对引用所需的基准目录。技能文件的沙盒路径在内部使用 `sandbox_filepath` 字段，技能列表和导入 API 的响应中序列化为 `path`。技能内部的参考文档通过 `read_file` 按路径读取，即使文件名为 `SKILL.md`，也不作为独立技能加载。
写入会话 YAML 的 `user` 消息使用内部字段 `user_message_type` 标记用途，取值由 `UserMessageType` 定义。
`request` 表示本轮首条用户请求，`guidance` 表示执行中通过 inbox 收到的用户引导。
`runtime_context_reminder` 表示每轮重建的运行时提醒，`repeated_tool_call_reminder` 和 `model_call_error_reminder` 分别表示重复工具调用和模型调用失败提醒。
`tool_result_blocks` 表示工具结果中移到 `user` 消息的内容块。历史摘要、记忆整理和分词请求中的临时消息只含 `role` 和 `content`。
压缩后的对话保留系统提示词和本轮动态提示词，生成摘要、加载历史和整理记忆时按角色及内部字段过滤这些内容。
重复工具调用和模型调用失败提醒参与历史回放。发送给模型和分词服务前移除内部字段。
重复工具调用达到提醒阈值时，助手会在整批工具结果之后追加一次会话提醒，随会话历史和本轮执行记录保存。
技能文件的完整 `SkillInfo`（含正文和解析后的元数据）通过模块级读取函数上的 `alru_cache` 装饰器缓存，最多保留 1024 项，按最近使用顺序淘汰，由各 `SkillsLoader` 实例共享。
每次加载检查纳秒级修改时间、状态变更时间、文件大小和文件标识，将文件版本与实际路径、来源、工作区映射路径一起作为缓存键；文件变化后重新读取。
当前用户的过滤条件在每次加载时重新应用，不缓存访问权限判断；返回缓存对象的副本，避免调用方修改污染其他请求。
运行时提醒的变化位于历史之后。系统提示词中的内容变化仍会影响其后消息的前缀缓存命中率。

模型必须实际支持至少 200,000 tokens 的上下文，`llm.parameters.max_context_tokens` 低于此值时配置加载失败。
自动压缩阈值为 `int(max_context_tokens * 0.9) - 20000 - 13000`：默认按最大上下文窗口的 90%（向下取整），扣除 20K 摘要预算和固定 13K buffer；配置的 `max_tokens` 必须严格大于 20,000 tokens 的摘要预算，否则配置加载失败。
例如 200K 窗口时，在 147,000 tokens 触发，预算包含工具定义、系统提示词和运行时提醒。

每轮结束的 `token_usage.context` 为 JSON。`上下文使用率` 以最大压缩上限作为展示总上限，
`上下文明细` 直接按中文名称返回各部分和 `剩余空间` 的词元数和比例，
各部分包括系统提示词、用户上下文、长期记忆、
技能、对话消息、系统工具及 MCP 工具；空动态内容不产生分项。
每项包含原始整数 `词元数` 和数值 `占比`（该项词元数 / 最大压缩上限，0.01 表示 1%，最大为 1），
所有分项词元数相加等于总占用，包含本轮最终回答；这些数值由 vLLM 对相应内容执行聊天模板分词得到，
与供应商返回的本轮累计输入/输出消耗分开统计。
各块直接调用 vLLM 计数并累计结果，保留每次独立模板渲染包含的固定开销，不再单独扣减或列出请求封装。
系统工具和 MCP 工具分别按各自启用的定义独立计算，只附加聊天模板要求的空用户消息。
`xpeech/agent/token_usage.py` 独立处理展示用的分项统计、格式化和事件组装；动态上下文在组装时直接使用中文分项名。
压缩判断使用消息与工具的 vLLM 整包计数；展示使用各块独立计数后相加的结果，两者无需严格一致。
不展示压缩预留或安全余量。`剩余空间` 为最大压缩上限扣除实际占用后的剩余空间，最低为 0。
总占比及各项占比最多显示 100%，按原始词元数计算。后端组装 `上下文使用率`，并在顶层返回整数形式的
`输入 Token`、`输出 Token`、`总 Token` 和 `大模型请求次数`。
网页端低于 1,000 直接显示整数，达到 1,000 或 1,000,000 时分别用 `k` 或 `m` 向下取整。
统计菜单旁的饼图展示各块 Token 和占窗口比例。飞书将总 Token 向下取整为 `k` 格式。

预算只在初始化时计算：压缩目标为触发阈值的一半，原文保留预算为压缩目标减去 20K 摘要预算。
保留三级压缩：优先保留最近 7 到 2 天的原文；放不下时按完整回合缩小范围，最多保留最近 20 回合；
连最近一个回合也放不下时，整体生成摘要。三层共用预算，选定范围后只生成一次任务交接摘要。
压缩以 `request` 为回合边界，`guidance` 保留时间戳并归入当前回合。
两种提示词统一放在 `xpeech/agent/prompt/consolidation.py`：`SUMMARY_PROMPT` 用于会话总结，保留当前任务、用户约束、执行进度和待办事项。
`MEMORY_PROMPT` 用于长期记忆整理，提取跨会话有用的偏好、事实、决策和经验，
合并现有记忆后调用 `save_memory` 保存；没有新增值得记录的信息时跳过保存。
摘要和长期记忆整理的输出上限统一固定为 20,000 tokens，无需配置。
生成后复核包含系统提示词、运行时提醒及工具定义的总大小。超出压缩目标时记录 warning，继续使用压缩结果。
摘要为空或被截断时终止本次请求并保留原始历史。

## 自我改进与经验学习

原有 `memory` skill 保持原来的长期事实、偏好和会话摘要能力。独立的 `self-improving` skill 按需选用：

- 用户明确纠错，例如“不是这样，你又漏了校验”。
- 用户要求记住长期做法或教训，例如“以后都按这个格式”“下次别再犯”。
- 用户要求复盘改进，例如“总结这次经验，下次怎么改”。
- 用户查询或管理学习经验，例如“上次学到了什么”“整理项目经验”“忘记这条规则”“导出学习记录”。
- 当前任务匹配本轮提醒中的备忘录目录树时，先读取该分类的 `必读.md`，再读取相关主题文件。

模型根据用户意图从技能描述中选用，不通过固定关键词匹配；普通问答、一次性修改、单纯提供事实或任务结束不单独触发。
学习流程由模型结合上下文执行；它不会训练模型权重，也不保证每轮都产生记录。
学习数据保存在每个用户工作区的 `memory/self-improving/`，同一用户跨会话共享，不同用户隔离：

- `{分类}/必读.md`：该类任务执行前必须读取的纠错规则和关键边界，在目录树中排在分类首位。
- `{分类}/{主题}.md`：具体知识、方法和经验，按需读取正文。

初始化只创建缺失的数据目录，已有内容不会覆盖。Python 函数 `build_memo_tree()` 扫描真实目录名和文件名，生成两层字符树用于本轮备忘录目录提醒，无需维护索引文件。
分类和文件按名称排序，必读优先；空分类、隐藏项、根层文件、符号链接和更深层内容不展示。没有备忘录时不注入空树，扫描失败时提示未加载。
写入和整理时最多保留 12 个分类，每个分类最多 32 个文件，包含 `必读.md`；目录名和文件名主体（不含 `.md`）最多 20 字。
优先复用已有分类和文件，阅读后总结、合并和修订，不按每次对话不停追加。超限时聚合相近主题或分类，保持两层结构。
`memory/MEMORY.md` 沿用现有的自动加载机制；本技能只有在经验非常重要、长期稳定且已确认时，才把简短摘要写入这里。
用户明确的长期要求按原范围采用，已验证的技术方法可直接记录，未验证推测不会成为必读规则；不按固定次数晋升。原有 `memory` skill 保持不变，`HISTORY.md` 继续保存会话摘要，经验遗忘不删除会话记录。
可直接询问“你学到了什么”“显示这个项目的经验”“记忆统计”“忘记某条规则”或“导出学习记忆”。

发现重复、分类超限或用户要求整理时，skill 会指导 Agent 合并内容，保留有效规则、证据及适用范围。目录树是每次构建提示词时的快照，后续构建时自然反映文件变化；扫描函数不自动聚合或截断。
详情见 [自我改进技能说明](xpeech/agent/skills/buildin/self-improving/SKILL.md)。

## 发送消息

需要从自有业务后端、机器人通道或其他服务完整接入聊天、SSE 事件、追问回调和文件下载时，
请参阅 [后端接入说明](docs/backend-integration.md)。

需要将现成聊天界面嵌入业务网站时，请参阅 [iframe 嵌入接入文档](docs/iframe-integration.md)。

`/chat` 需要带用户 `sub` 的 Bearer JWT，并通过必填的 `x-sender-name` 请求头传入非空发送者名称。
用户 ID 只取已验签 JWT 的 `sub`；用户名包含非 ASCII 字符时，可以使用 UTF-8 URL 编码。

`user_id` 是用户的稳定标识（例如飞书工号），用于隔离工作区、技能和 MCP 连接；`session_id`
标识该用户的一次会话，用于隔离上下文、并发聊天和提问回答。同一个用户可以同时拥有多个会话。
所有通道均必须传入非空请求头 `x-session-id`，只接受规范的小写连字符 UUIDv7，
省略、空值或其他格式均返回 HTTP 422。
Web 客户端为新会话生成 UUIDv7，不提供默认会话；只有飞书桥接使用其 channel 内定义的固定
`DEFAULT_SESSION_ID`，并在聊天和答题请求中显式传入。
直接调用后端 `/chat_sync` 时，每次请生成新的 UUIDv7 作为 `x-session-id`。
同步执行从空历史开始，复用已有 ID 会覆盖同一通道、同一用户的对应会话历史。
Web 前端和飞书定时任务会在每次同步执行前自动生成新 ID。Web 代理校验并原样转发前端传入的 `x-session-id`。
飞书通道的流式聊天和 `/chat_sync` 均向模型提供后台任务工具
`feishu_schedule_cron`、`feishu_schedule_once`、`feishu_schedule_list` 和 `feishu_schedule_cancel`。
对外接口和飞书任务管理接口都从 JWT `sub` 读取用户身份。代码字段使用 `user_id`，Shell 通过 `SHELL_USER_JWT` 携带身份，
OAuth2 用户标识配置使用 `user_id_claim`。

会话历史按用户 ID 编码后的子目录隔离，保存在 `session_history_path` 目录中，文件名固定为
`channel=[channel]&session_id=[session_id].yaml`（各值使用 URL 编码）。YAML 顶层直接保存原始上下文消息列表。
读取时，无法解析或不符合当前格式的 YAML 历史文件会被删除，当前聊天按空会话继续。
普通会话和后台任务执行历史使用相同格式，
不保存执行类型。后台任务每次执行时生成 UUIDv7 格式的 `session_id`，保存历史时直接复用此 ID；
执行时间以文件修改时间为准。
`llm.max_history_days` 控制历史文件的保留天数。加载历史时会清理超过保留天数未更新的文件，
并删除历史目录中不符合上述命名格式的文件。Web 客户端用于还原界面的原始事件历史另存于
`web_client.session_history_path`，由 `web_client.max_history_days` 独立控制，详见“Web 客户端”。
模型可感知当前 `session_id`，并通过 `list_sessions` 和 `read_session` 分页查看当前用户已保存的
普通会话及后台执行历史。历史查询只读，不会切换当前会话或自动合并其他会话的上下文。

同一会话同时只允许一个 `/chat` 请求，重复请求返回 HTTP 409；同一用户的不同会话可以并发运行，
并共享 workspace。文件读写和锁统一由 `xpeech/utils/file_io.py` 管理，同一路径的单次读写互斥，
覆盖写入通过同文件系统中的临时文件原子替换，读取会等待正在进行的受保护写入完成。
普通工作区文件在读取、处理和写回之间不持续持锁，并发编辑仍可能互相覆盖。
同名附件会在上传完成后原子分配名称，避免相互覆盖；
工作区模板只在文件不存在时创建。长期记忆整理按 `memory/MEMORY.md` 路径串行执行，
锁覆盖读取旧记忆、模型整理和保存新记忆，历史摘要追加也按文件串行执行。

上述锁适用于当前单进程 backend（`workers=1`）。Shell 和 MCP 直接操作文件时，
需要自行协调并发；同一文件的完整覆盖写入仍以后写入的内容为准。多会话同时处理文件时，
建议使用不同的输出路径。

代码中单独调用 `LockedFile(path).read_text()`、`write_text()`、`append_text()` 等方法时会自动
加锁。同一路径的不同对象共享同一把锁。需要保护多个步骤时，使用
`async with file.transaction()`，块内通过同一个 `file` 操作，已有锁会复用。
也可写成 `async with file.transaction() as locked`，其中 `locked` 就是传入的 `file` 对象。
其他任务的独立调用或新建的 `LockedFile(path)` 仍需获取锁。事务内创建的工具子任务可以
继承当前对象的事务，但应在退出上下文前等待其完成；此处的事务只提供互斥，不提供回滚。

```bash
curl -N -X POST "http://localhost:7878/chat" \
  -H "Authorization: Bearer <JWT>" \
  -H "x-session-id: 018f0000-0000-7000-8000-000000000001" \
  -H "x-sender-name: demo-user" \
  -F 'content=[{"text":"你好，介绍一下你自己"}]'
```

上传文件：

```bash
curl -N -X POST "http://localhost:7878/chat" \
  -H "Authorization: Bearer <JWT>" \
  -H "x-session-id: 018f0000-0000-7000-8000-000000000001" \
  -H "x-sender-name: demo-user" \
  -F 'content=[{"text":"帮我看看这个文件"}]' \
  -F "files=@example.txt"
```

响应是 SSE 流，可以边生成边读取。

需要停止生成时，使用相同用户的 JWT 和会话 ID 调用 `POST /chat/stop`，无需请求体或
`x-sender-name`。返回 `{"stopped": true}` 表示已取消该会话的生成任务，并回收它占用的
大模型并发名额；没有活跃任务时返回 `{"stopped": false}`。停止也适用于等待模型名额或
等待用户回答的任务；原 SSE 流随后结束，不保证发送 `token_usage`。
停止或异常退出时，Agent 会在 `finally` 保存已经加入上下文的消息。停止 API 等待历史保存收尾后返回。
Web 客户端提供对应的 `POST /api/chat/stop` 代理入口，使用现有登录 Cookie 或嵌入 JWT。
停止状态保存在当前 backend 进程内，部署时需与 `/chat` 一样按 JWT `sub` 路由到同一实例。

```bash
curl -X POST "http://localhost:7878/chat/stop" \
  -H "Authorization: Bearer <JWT>" \
  -H "x-session-id: 018f0000-0000-7000-8000-000000000001"
```

需要模型输出 JSON 对象时，在本次用户消息中加入完整标记 `::请严格以JSON格式回复::`，例如：

```text
列出三个 RSS 新闻源，包含名称和链接。::请严格以JSON格式回复::
```

标记必须精确匹配，前后的 `::` 均不可省略。普通的 `JSON`、`json` 或不带符号的“请严格以JSON格式回复”不会触发。
标记保留在发送给模型的原始文本中，仅对本次请求生效，不会因为历史消息里有该标记而延续到下一轮。
此规则适用于 `/chat`、`/chat_sync` 及通过这些接口接入的网页和飞书渠道；
模型仍需配置 `llm.support_json_output = true`，否则返回 HTTP 400。
开启后为大模型请求添加 `response_format={"type":"json_object"}`，不额外修改提示词。
API 不再通过 `json_output` 表单参数控制输出格式，仅按本次消息中的完整标记判断。
`/chat` 的响应仍为 SSE，JSON 内容通过 `assistant` 事件分片返回，需拼接完整的最终回复后再解析 JSON。

### 内置命令

普通实时消息如果只包含一个文本块，且去除首尾空白后以 `/` 开头，会先由后端按内置命令处理，
不会把命令文本直接交给大模型。支持以下命令：

- `/help`：显示可用命令列表并结束本次请求。
- `/new`：先总结当前上下文并保存需要保留的记忆，再清空会话历史，开始新会话。
- `/clear`：直接清空会话历史，不进行记忆总结。
- `/feishu-auth`：为当前用户发起飞书设备授权，申请适配 lark-cli `v1.0.101` 的 223 项预设用户权限和 `offline_access`。当前授权已覆盖清单时直接复用。命令后的文字会被忽略。
  授权待确认时，命令回复包含 Markdown 授权链接。需要手动填写时同时显示用户码。
  Web 和飞书私聊均可点击确认。已有授权覆盖全部预设权限时，服务会复用可用的访问令牌，或刷新后重新核对权限。
- `/mcp-auth`：使用 Markdown 表格列出当前用户可见的 OAuth2 MCP 服务，包含 MCP 名称、授权链接、描述和「需要内网」。未授权的服务排在前面，各组按 MCP 名称排序。已授权的行显示「已授权」，待授权的行提供链接，必要时附上用户码。描述取自服务配置，合并为单行，最多 60 个字符。
  飞书机器人可预置一个发送 `/mcp-auth` 的固定快捷指令，用户也可在私聊或 Web 中直接发送该命令。
  后端按当前用户、通道和组织应用 MCP 的 `filter`。令牌服务按 MCP 服务名和用户 ID 在内存中保存待确认链接。
  再次发送命令时，剩余有效期超过 60 秒的链接会复用，剩余 60 秒或更少时重新申请。授权完成后再次发送命令即可查看剩余待授权项。
  当 `[tool.mcp].token_manager_callback_public` 为 `false`（默认值）且该行提供授权码链接时，「需要内网」显示 `✓`，其他情况留空。

命令回复通过 `command` 事件的 `context` 返回 JSON 字符串，解析后包含 `type` 和 `content`。
帮助、状态提示和排队回执使用 `{"type":"raw","content":"原文"}`，授权链接使用 `{"type":"markdown","content":"Markdown 正文"}`。
Web 和飞书添加独立的「[命令]」标题，并在下方按类型渲染正文。

`/new` 和 `/clear` 后面可以继续填写消息正文；后端完成上下文处理后，会把命令后面的内容作为
新上下文中的第一条用户消息继续交给 Agent。例如：

```text
/new 帮我规划下一季度的工作
/clear 忽略之前的讨论，重新分析这个问题
```

未知命令会返回错误并提示使用 `/help`。后台定时任务不会触发这些命令。

每次成功完成的普通对话都会通过 SQLModel 追加到共享 PostgreSQL 数据库的
`conversation_records` 表，
包含 `user_id`、`session_id`、`request_id`、`channel`、`sender_name`、`user_question`、`model_response`、
`input_tokens`、`output_tokens`、`model_call_count`、`created_at` 和 `duration_s`，以及自增 `id`。`created_at` 是应用写入记录时的 UTC 时间，`duration_s` 是本轮 Agent 处理耗时（秒）。
每次问答新增的消息另存为 `data/session/record/<request_id>.yaml`；目录由
`[path].session_record_yaml_path` 配置，文件名使用当前请求的 `request_id`。
YAML 包含本轮用户消息、工具调用、工具结果和最终回答，不包含旧会话历史；上下文压缩前的本轮原始消息也会保留。
大屏的会话查询结果支持逐条下载 YAML。

对话记录、Web 用户与会话、飞书令牌的建表和业务读写统一使用 SQLModel；
定时任务使用扩展了可查询字段的 APScheduler SQLAlchemyJobStore，所有服务统一读取 `conf.toml` 的
`[database]` 配置，使用同一个 PostgreSQL 数据库。同步服务使用 `sqlmodel.create_engine` 和
`Session`，异步服务使用异步 engine 和 SQLModel `AsyncSession`，驱动为 psycopg 3。
同步与异步连接统一显式使用 `READ COMMITTED`（读已提交）隔离级别。
Web 用户及登录会话表为 `users`、`sessions`，飞书令牌表为 `lark_token_sessions`、
`lark_device_authorizations`，定时任务表为 `feishu_scheduled_jobs`。

```toml
[database]
host = "postgres"
port = 5432
name = "xpeech"
username = "xpeech"
password = "replace-with-a-database-password"
sslmode = "prefer"
connect_timeout = 10
pool_size = 5
max_overflow = 5
```

默认主机名 `postgres` 对应 Compose 中的数据库服务。本地直接运行时，将 `host` 改为
`127.0.0.1` 或实际数据库地址，并预先创建数据库及账号。服务启动时会自动创建所需表。
所有服务必须使用同一组数据库配置。
连接参数仅从 `conf.toml` 的 `[database]` 读取。
`database.py` 在每个进程中各创建一个同步、异步 engine，通过获取函数复用；
仓库和建表函数显式接收 engine。连接池上限按每个进程、每个 engine 计算，
多副本部署时需要相应设置 PostgreSQL 的连接数。
Compose 自带 PostgreSQL 服务，数据持久化到项目的 `data/postgres` 目录，数据库、用户和
密码默认均为 `xpeech`，可在 `.env` 中通过 `POSTGRES_DB`、`POSTGRES_USER`、`POSTGRES_PASSWORD`
覆盖，仅用于初始化数据库。
PostgreSQL 默认通过宿主机的 `7890` 端口对外提供连接，可在 `.env` 中设置
`POSTGRES_PORT` 调整对外端口；Compose 内部仍使用 `postgres:5432`。
Compose 将 PostgreSQL 最大连接数默认设为 `256`，可通过 `.env` 中的
`POSTGRES_MAX_CONNECTIONS` 覆盖。修改后运行 `docker compose up -d postgres`
重建数据库容器使配置生效，期间数据库连接会短暂中断。
应用统一读取 `conf.toml` 的 `[database]` 连接配置，数据库名、账号和密码应与初始化配置一致。

旧 SQLite 文件不会自动导入 PostgreSQL；升级已有部署时，需要先导入旧数据再切换服务。
旧的 `path.session_record_path`、`path.session_schedule_path`、`web_client.database_path`、
`feishu.lark_cli.database_path` 配置不再使用。原有 YAML 文件可继续放在 `session_record_yaml_path` 目录中。
数据库集成测试使用 `XPEECH_TEST_DATABASE_URL` 指定的 PostgreSQL，每个测试创建并删除独立 schema；
未设置该变量时跳过数据库集成测试。

```bash
XPEECH_TEST_DATABASE_URL='postgresql://test_user:test_password@127.0.0.1:5432/xpeech_test' uv run pytest
```

测试账号需要具有测试库的 `CREATE` 权限，以创建临时 schema；测试结束后自动删除。

## 飞书定时任务

在飞书会话中可以直接用自然语言要求 Agent 创建、查看或取消定时任务，例如“明天上午 9 点提醒我
提交周报”或“每天上午 9 点发送一份行业简报”。Agent 使用 `feishu_schedule_once` 创建单次任务，
使用 `feishu_schedule_cron` 创建周期任务，使用 `feishu_schedule_list` 查看、`feishu_schedule_cancel` 取消任务。
这四个工具仅在飞书通道提供，查看和取消操作只会
作用于当前用户拥有的任务。每个用户最多同时保留 4 个定时任务。

创建任务时，两个工具都需要 `prompt`，并且只接收各自的时间字段：

- `feishu_schedule_once` 的 `run_at`：单次任务的 ISO 8601 时间，例如 `2099-01-01T09:00:00+08:00`，调用时按当前日期计算未来时间。时区可以省略；
  省略时按服务端系统本地时区解释。建议显式携带时区偏移，避免部署环境变化产生歧义。
- `feishu_schedule_cron` 的 `cron`：周期任务的标准 5 段 cron 表达式，例如 `0 9 * * *` 表示每天 9:00。
  分钟字段允许单个 `0–59` 的分钟值，或两个相差 30 分钟的值，如 `0,30`、`11,41`、`15,45`。
  不允许 `*`、步长、范围及其他组合，每小时最多执行两次。
  用户未指定具体分钟时，建议避开整点、半点等常见时间，以避免并发高峰；指定时间则按用户要求执行。
- 时间字段必填且不能为 `null`、空字符串或纯空白；不要向工具传入另一种任务的时间字段。

飞书渠道启动时读取 `[database]` 指定的 PostgreSQL 数据库中的 `feishu_scheduled_jobs` 表。
表中可直接查询 `user_id`（飞书工号）、`sender_name`（创建时的显示名）、
`schedule_value`（cron 表达式或单次任务的 ISO 8601 时间）和 `prompt`（原始任务提示词）。
飞书渠道启动时自动为已有任务表补列，并从任务状态回填。可用以下 SQL 查看创建者、任务内容和下次运行时间。

```sql
SELECT id, user_id, sender_name, schedule_value, prompt,
       to_timestamp(next_run_time) AT TIME ZONE 'Asia/Shanghai' AS next_run_at
FROM feishu_scheduled_jobs
ORDER BY next_run_time;
```

backend 通过 `api --feishu-url` 管理任务，飞书通过 `feishu --chat-url` 调用 `/chat_sync` 执行。
Compose 将后者设置为 Nginx 地址。

任务管理接口只接受带 `aud=xpeech:feishu-schedule` 和用户 `sub` 的内部 JWT，忽略 `x-user-id`。请求和响应使用 JSON。

| 接口 | 请求 / 响应 |
| --- | --- |
| `POST /schedules` | 请求包含 `prompt`、`run_at` 或 `cron`、`sender_name`、`session_metadata`（必须包含 `open_id`）；返回 `{"task": {...}}` |
| `GET /schedules` | 返回 `{"tasks": [...]}`，仅列出当前用户任务 |
| `DELETE /schedules/{job_id}` | 返回 `{"job_id": "...", "cancelled": true}`；不存在或非当前用户任务返回 404 |
| `GET /health` | 无需鉴权，调度器运行返回 200，否则返回 503 |

`task` 包含 `job_id`、`prompt`、`schedule_type`、`schedule_value`、`next_run_time`。
业务参数不合法或超过每用户 4 个任务的限制返回 400，请求结构错误返回 422，错误位于 `detail`。

任务会跨服务重启持久化，但不会补跑停机期间错过的任务：过期的单次任务会被删除，周期任务会推进到
下一次未来执行时间。任务触发后会随机等待 0～3 分钟以分散并发，然后在独立的后台 Agent 运行中执行；
执行记录会追加到会话工作区的 `memory/HISTORY.md`，实际任务结果通过飞书卡片发送给用户。

## 统计接口

统计接口使用以 `jwt.secret_key` 签发的内部 Bearer JWT，统一位于 `/statistics`：

- `GET /statistics`：问答量、活跃用户（按 `user_id` 去重）、模型调用次数、Token 和平均耗时总览。
- `GET /statistics/timeseries`：按 `hour`、`day`、`week` 或 `month` 返回使用趋势，默认使用
  `Asia/Shanghai` 时区分桶。
- `GET /statistics/users`：按问答次数倒序返回用户统计。
- `GET /statistics/sessions`：按最近活跃顺序返回用户统计，按 `user_id` 聚合。
- `GET /statistics/records/latest?limit=20`：按 ID 倒序返回最新完整问答，供滚动大屏使用。
- `GET /statistics/channels`：返回可查询的渠道；完整问答记录包含 `channel`。
- `GET /statistics/records/<record_id>/yaml`：下载指定问答本轮新增消息的 `<request_id>.yaml` 文件。
- `GET /statistics/records/export?channel=<channel>&user_id=<user_id>`：按渠道、用户和可选 `keyword` 导出全部匹配问答为 CSV；渠道必填。
- `GET /statistics/records?channel=<channel>&user_id=<user_id>`：按渠道、用户和可选问题关键词 `keyword` 分页查询。
- `GET /statistics/records?after_id=<id>`：按 ID 正序返回指定 ID 之后的完整问答，供大屏增量刷新使用。

统计时间筛选使用左闭右开区间：`start_at <= created_at < end_at`。列表接口支持 `limit` 和
`offset`，其中 `limit` 最大为 100。服务端会按完整查询参数缓存结果 5 秒，并合并相同参数的并发查询。
完整问答接口仍返回 `Cache-Control: no-store`，避免浏览器或代理持久缓存问答内容。

```bash
curl "http://localhost:7878/statistics/records/latest?limit=20" \
  -H "Authorization: Bearer <INTERNAL_JWT>"
```

## MCP 工具

外部工具通过 MCP Server 接入，在 `conf.toml` 的 `[tool.mcp_servers.<name>]` 下配置。
Xpeech 将服务名中的每个下划线替换为连字符，再去掉两端的连字符。例如 `_-crm_ops--` 显示为 `crm-ops`，`crm__hr` 显示为 `crm--hr`。
处理后的服务名必须由 1 至 32 个英文字母、数字或连字符组成。名称不合规或处理后重名时配置加载失败。
服务名预处理后，按 DeepSeek Harness（DSH）的规则生成 `mcp__<server>__<tool>`。完整名称只含英文字母、数字、下划线和连字符且不超过 64 个字符时原样保留。
解析时只按前两处 `__` 分割，工具名中的前导、末尾和连续下划线均保留。
如果含有非法字符或超过长度上限，将非法字符的每个 UTF-16 码元替换为一个下划线，最多保留前 51 个字符，再追加下划线和 12 位十六进制哈希。哈希由预处理后的服务名、空字节和原始工具名拼接后按 UTF-8 编码计算 SHA-256 得到。
例如 `automotive-intelligence-research` 正好 32 个字符，工具名在 25 个合法字符以内时可完整保留。调用 MCP 时仍使用原始工具名。
同一服务的多个已启用工具如果生成相同的注册名，该服务本次工具发现失败。
升级已有部署时，请从 `[llm]` 删除 `tools_python_package`、`default_tools` 和 `custom_tool_names` 中已有的键。

使用用户 JWT 调用 `POST /mcp/warmup` 可提前连接当前用户、通道和组织允许访问的 MCP Server，并在后台并发发现工具。无需请求体或 `x-session-id`。启动发现后返回 HTTP 204，连接和工具发现可以继续运行。

Web 客户端在对话界面首次可见、切换会话或重新可见时，通过 `POST /api/mcp/warmup` 发起预热。飞书应用需订阅[用户进入与机器人的会话](https://open.feishu.cn/document/group/chat-member/event/bot_p2p_chat_entered)事件 `im.chat.access_event.bot_p2p_chat_entered_v1`。收到事件后，飞书渠道按操作者的 `open_id` 查询工号并以该用户身份发起预热。

聊天与预热共享连接和工具发现任务。聊天开始时仍会启动发现，已就绪的普通工具可用于首次模型请求，较慢的服务就绪后再将工具加入后续请求。

服务设置 `defer_loading = true` 时，模型通过 `tool_search` 查询工具定义，通过 `tool_call` 统一调用。已知完整注册名和参数时可直接调用，例如 `{"name":"mcp__lightpanda__markdown","arguments":{"url":"https://example.com"}}`。无参数时传 `"arguments":{}`。Lightpanda 的内置技能提供工具选择和用法说明。

`tool_search` 的 `query` 支持完整注册名精确查询，也可按工具名称、用途和参数进行 BM25 搜索。服务名加关键词可限定搜索范围。只填服务名时按注册名排序。`limit` 接受 1 到 8 的整数，省略或传 `null` 时默认为 8。
结果为 JSON，`tools` 包含前 `limit` 个匹配工具的完整函数定义，包括 `name`、`description` 和 `parameters`。接下来的最多 `limit` 个匹配名称列在 `other_matches` 中。`connecting_servers` 列出正在连接或发现工具的延迟 MCP 服务名。

搜索结果随对话消息计入上下文。模型请求的 `tools` 只包含两个通用入口和直接注册的工具。`tool_call` 按当前会话已注册的延迟工具查找目标并执行参数校验和确认规则。历史回放和上下文压缩均不影响调用。连接断开时，已注册的工具仍可搜索，调用时会尝试重连，并将失败结果交给模型。

Agent 可调用无参数的 `list_deferred_or_unready_mcp_servers` 工具，查看当前通道的所有延迟加载服务和未就绪的普通 MCP 服务。查询结果使用 Markdown 二级标题（`##`）列出服务名、状态和是否延迟加载。用途说明紧跟标题，保留原有换行和缩进，服务之间用空行分隔。整个查询结果超过 `[tool].max_result_chars` 时，执行器将全文保存到工作区的 `tool-results/`，并返回预览和相对路径。这里的服务名是工具注册名 `mcp__<server>__<tool>` 的 `<server>` 字段。将该名称放在搜索词开头，可以将搜索限定在该服务。`connecting_servers` 使用同一个服务名。

查询只读取本地状态，不等待连接或探测远端。普通服务在工具已就绪（`ready`）、已重连但尚未重新发现工具（`connected`）或连接因空闲被回收（`idle`）时省略。延迟加载的服务始终列出。
`idle` 时无需等待，已注册的工具可照常搜索和调用，调用时自动重连。
仅显式配置 `oauth2` 的 MCP 服务参与 OAuth2 发现和 `/mcp-auth`。匿名服务配置 `transport` 和 `url` 即可直接加载工具。启用 OAuth2 的服务需要授权时，状态为 `authorization_required`，用户发送 `/mcp-auth` 获取链接。
MCP 令牌服务的 `POST /v1/token/resolve` 接收 `mcp_name` 和 `start_authorization`。后台发现传 `false`，`/mcp-auth` 传 `true`。
其他状态包括正在连接或发现工具（`connecting`）、上次连接或发现失败（`unavailable`）和未连接（`disconnected`）。连接失败后，下次对话会立即在后台重新连接，无需等待固定冷却时间。并发会话共享正在进行的连接和工具发现任务。

每个 MCP 可配置 `description` 说明用途。所有服务在握手后按 `instructions`、`serverInfo.description`、配置里的 `description` 的顺序选用第一项非空说明。查询尚未就绪的普通服务时展示配置里的说明，查询延迟加载的服务时展示连接记录中的说明。查询结果即时读取这些信息，后台发现完成时同名覆盖注册查询工具，供后续模型请求使用更新后的描述。服务名称、用途、状态和工具均先按 `filter` 筛选；未匹配的 MCP 不会连接或展示。未配置 MCP 或筛选后为空时，不注册 `list_deferred_or_unready_mcp_servers`。

### 远程 MCP OAuth 授权

```toml
[tool.mcp_servers.crm]
transport = "streamable-http"
url = "https://mcp.example.com/mcp"

[tool.mcp_servers.crm.oauth2]
# client_id = "指定的客户端 ID"
# client_secret = "指定的客户端密钥"
# scopes = ["crm:read"]
```

需要 OAuth2 时，在服务配置中写 `oauth2 = {}` 或声明上面的空子表。支持动态注册时空表即可，可在子表内分别指定客户端 ID、密钥和权限范围。服务须使用 `streamable-http` 或 `sse`，通过 HTTPS 连接并校验 TLS 证书，且不能同时配置 `command_authorization_token_template` 或 `headers`。SSE 使用 GET 建立事件流，向服务端公布的同源地址 POST 消息。两类请求均携带授权后的 Bearer 令牌。

令牌服务对 MCP 地址发出一次 GET 请求，只读取响应头。收到 `401` 时优先使用 `WWW-Authenticate` 中的同源 `resource_metadata` 地址。没有可用地址时依次查找服务路径和根路径下的 well-known 资源元数据。未发布资源元数据时，直接查询该地址的授权服务元数据。明确配置的 `scopes` 优先，其次使用挑战头的 `scope`，最后使用资源元数据中的 `scopes_supported`。

新授权优先使用配置中的 `client_id`。省略该字段时，每次发起新授权都通过授权服务的注册端点动态获取客户端 ID。可单独填写 `client_secret`，使用动态 ID 和配置密钥换取及刷新令牌。服务商须支持相应的客户端认证方式。配置 `scopes` 后只请求列出的权限，`scopes = []` 省略请求中的 `scope` 参数，由服务商决定默认权限。每次新授权使用覆盖配置时，令牌服务记录一条 WARNING 日志，列出服务名和字段名。

授权方式由远端元数据决定，优先使用授权码。只有授权服务器在 `code_challenge_methods_supported` 中声明 `S256` 时，才在授权链接和换取令牌的请求里附带 PKCE 参数。未声明时仍校验一次性 `state` 和适用的 `issuer`。服务明确声明支持设备码并提供设备授权端点时，可在授权码流程不可用时使用设备码。

省略 `scopes` 时，如果授权服务在 `scopes_supported` 中声明 `offline_access`，且 `grant_types_supported` 包含 `refresh_token` 或省略该字段，Xpeech 自动追加 `offline_access`。显式指定权限时，需将 `offline_access` 写入列表才能请求离线访问。动态注册、授权码和设备码流程共用同一范围。申请离线访问时，授权码链接携带 `prompt=consent`。服务商签发刷新令牌后，令牌服务会在访问令牌到期前自动续期。

重新加载 `conf.toml` 后，在 Web 或飞书私聊发送 `/mcp-auth` 获取链接。用户在自己的浏览器打开链接，登录服务商账号并确认授权。令牌服务接收浏览器回调，设备码流程则在后台轮询。令牌服务取得令牌后直接保存。看到「授权成功」后返回原页面重新发送原消息，backend 使用当前用户的 Bearer 令牌连接 MCP，执行初始化和 `tools/list`。无法刷新或服务要求增加 scope 时，重新发送 `/mcp-auth`。

在 `conf.toml` 中填写浏览器可访问的完整 HTTP(S) 回调地址，包含路径，省略查询参数和片段。

```toml
[tool.mcp]
token_manager_callback_url = "https://tokens.example.org:7884/mcp/oauth2/callback"
token_manager_callback_public = false
```

所有 MCP 服务共用此地址。令牌服务启动时从 `token_manager_callback_url` 提取路径并注册 GET 路由。授权服务在回跳时附加参数，令牌服务通过一次性 `state` 确认服务和用户。预注册客户端需在服务商处登记与配置一致的地址。直接访问宿主机时使用 `MCP_TOKEN_MANAGER_PORT` 对应的端口。使用反向代理时，填写浏览器访问的地址，转发时保留路径和回调参数。

回调已开放公网访问时，将 `token_manager_callback_public` 设为 `true`。该开关用于计算 `/mcp-auth` 表格中的「需要内网」，公网访问由部署网络和代理配置决定。

升级时，将 `[tool.mcp]` 下的 `token_manager_url` 替换为 `token_manager_callback_url`，同步更新预注册客户端的回调地址。若仍有旧字段 `[tool].mcp_token_manager_url` 或 `[tool.mcp].token_manager_internal_url`，请删除。API 启动参数 `--token_manager_url` 仍须提供 backend 访问令牌服务的 HTTP(S) 源地址，Compose 在 `compose.yaml` 中设置该参数。

内网和公网 HTTPS MCP 均可显式启用 OAuth2 自动发现。MCP 域名的所有解析地址均为内网地址时，允许使用独立的内网授权服务。公网 MCP 的元数据、授权端点和重定向必须指向公网。

授权及凭据以已鉴权用户 ID 和 MCP 服务名为键。使用现有静态 `Authorization` 配置可显式接入共享账号。

#### MCP OAuth 数据表

令牌服务启动时在 PostgreSQL 中创建 `mcp_oauth_tokens` 表，主键为 `(mcp_name, user_id)`。成功取得令牌后，保存资源地址、已授予权限、令牌、有效期和下次维护时间。时间字段使用 Unix 秒。客户端 ID 配置变更仅影响新授权。只有存在刷新令牌时，才会在 `refresh_client` JSON 列保存刷新所需的令牌端点、签发时的客户端 ID、认证方式及动态密钥。手动密钥从配置读取。访问令牌、刷新令牌和动态密钥均以明文保存，请限制数据库和备份的访问权限。刷新时原子更新令牌和刷新凭据。服务启动时清理已移除或关闭 OAuth2 的服务记录，令牌过期且无法刷新时删除对应记录。

待确认的授权链接、一次性 `state`、PKCE 验证值、设备码、轮询计划和追加权限请求保存在令牌服务内存中。重新获取链接失败时，原链接和设备码轮询在有效期内继续可用。重启后已签发的令牌仍可使用，未完成的授权需要重新发送 `/mcp-auth`。使用配置密钥时，颁发者和令牌端点仅在本次运行中绑定，重启后发起新授权时重新发现。

stdio Server 示例：

```toml
[tool.mcp_servers.filesystem]
transport = "stdio"
description = "读写工作区文件；任务需要本地文件操作时可等待此服务就绪"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
enabled_tools = ["*"]
execution_request_tools = ["write_*", "edit_*"]
execution_request_tool_prompts = { "write_*" = "覆盖已有文件或批量修改时需要确认，新增文件无需确认。" }
tool_timeout = 30
```

远程 MCP Server 示例：

```toml
[tool.mcp_servers.my-api]
description = "查询 CRM 客户资料和订单；客户、订单相关任务可等待此服务就绪"
url = "https://mcp.example.com/sse"
# 接入方需随服务提供会话可读取的 my-api 技能。
defer_loading = true
transport = "sse"
command_authorization_token_template = "curl --fail --silent 'https://auth.example.com/token?user_id=${user_id}'"
headers = { Authorization = "Bearer ${authorization_token}", X-User-ID = "$user_id" }
verify_tls = true
enabled_tools = ["search", "read_record"]
tool_timeout = 120
```

stdio MCP 始终绑定用户沙盒，使用当前用户 workspace 作为 MCP workspace root，不受 `user_scoped` 设置影响。
远程 MCP 的用户隔离模式使用当前用户 workspace，共享模式使用 `<cache_path>/mcp/server__<sha256>` 作为 MCP workspace root，其中哈希根据原始服务名计算。stdio MCP
进程通过与 Shell 共用的 bubblewrap 沙盒启动，以用户 workspace 作为 `cwd`，并将 `HOME` 设置为
`<workspace>/home`，覆盖继承的 HOME；MCP 的 `env` 禁止配置 `PATH` 和 `HOME`。工作区可读写，系统运行时、公共 HOME 配置和内置技能只读挂载；
进程使用独立 PID 命名空间，仅保留 `CAP_DAC_OVERRIDE` 以访问宿主机挂载目录，连接关闭时清理子进程。只读挂载仍禁止写入，网络保持可用。
MCP SDK 直接启动沙盒进程，`command` 和 `args` 经 `shlex.join()` 合并后统一通过沙盒内的 `bash -c` 执行，参数中的特殊字符保持字面值；可执行文件及其依赖必须位于沙盒可见的系统运行时目录
（例如 `/usr`、`/opt`）或当前工作区内，backend 私有目录中的虚拟环境和文件不会自动暴露。
缺少 bubblewrap 或沙盒启动失败时连接报错，不回退到宿主机执行。
模型传入的 MCP 参数保持透传；HTTP/SSE MCP 通过标准 `roots/list` 获取工作区目录，不修改远端 HOME。
stdio MCP、内置文件工具和 Shell 的相对路径基准保持一致。远程 MCP 服务若需
直接读写文件，必须能以相同绝对路径访问该目录。

普通搜索使用 `baidu_search` 和 `bing_search`，网页文本抓取使用 `web_fetch`。`browser_preview_base_url` 只负责生成
用户可访问的 HTML 预览 URL 前缀，FastAPI 路由由该 URL 的 path 部分自动注册；
`browser_preview_path` 只负责存放预览文件，两者没有
路径推导关系。`create_browser_preview` 会把目录复制到 `<browser_preview_path>/<uuid>/`；
传入目录时返回该 UUID 目录的 URL 前缀；传入单个 HTML 时保留源文件名，
并返回完整的文件 URL。

内置 [share-session 技能](xpeech/agent/skills/buildin/share-session/SKILL.md) 可将当前会话生成 HTML 分享链接。
默认直接生成包含用户消息和助手回复的对话分享，通过 `create_browser_preview` 发布单个 HTML 文件。
用户明确要求详细分享或摘要时，使用相应级别。分享基于当前可见上下文，早期内容已被压缩时会注明缺失范围。

字段说明：

- `description`：可选的服务用途说明，默认空字符串。供模型在连接完成前判断当前任务是否需要等待此服务。
- `command` / `args`：启动 stdio MCP Server 的命令和参数。
- `transport`：必填，取值为 `stdio`、`sse` 或 `streamable-http`。升级时需为每个 MCP 服务补上对应的传输方式。
- `url`：远程 MCP Server 的连接地址，使用 `sse` 或 `streamable-http` 时必填。
- `env`：仅用于 stdio Server 的环境变量，例如 `env = { API_KEY = "your-key" }`；HTTP/SSE 不允许配置。禁止设置 `PATH` 和 `HOME`，两者统一由沙盒管理。
- `command_authorization_token_template`：连接远程 MCP Server 前执行的取 token 命令，stdout 作为 `authorization_token`。
- `user_scoped`：是否按用户隔离远程 MCP 连接，默认 `false`；stdio 始终按用户隔离，远程 MCP 配置 `command_authorization_token_template` 时也强制隔离。
- `headers`：远程 MCP Server 的请求头，支持按用户替换占位符。
- `verify_tls`：是否校验远程 HTTPS 证书，默认 `true`。仅在自签名证书且无法安装内部 CA 时设为 `false`。
- `enabled_tools`：允许注册的 MCP 原始工具名或通配模式，默认 `["*"]` 表示全部注册；`[]` 表示全部禁用。
- `defer_loading`：默认为 `false`。设为 `true` 时，模型用 `tool_search` 查询定义，用 `tool_call` 调用。
- `execution_request_tools`：需要用户确认的 MCP 原始工具名或通配模式，默认 `[]`；`["*"]` 表示所有已启用工具都需要确认。例如 `["write_*", "delete_*"]`。
- `execution_request_tool_prompts`：工具名或通配模式到判断提示词的字典，默认 `{}`。仅对 `execution_request_tools` 命中的工具生效；匹配提示词后由模型填写 `request_user_confirmation` 决定是否询问，未匹配时每次都询问。多个 key 匹配时，使用配置顺序中的第一个。
- `filter`：资源过滤表达式，省略表示公共 MCP；表达式求值为真才连接并注册，语法和内置短名函数见上文「过滤表达式」。
- `tool_timeout`：单次 MCP 工具调用超时时间，单位秒。

`command` 和 `url` 只能二选一。`command_authorization_token_template` 仅适用于远程 MCP，每次
建立或重建用户连接时执行；命令中的 `$user_id` 和 `${user_id}` 会替换为当前用户 ID，
但命令不经过 shell。命令必须在 10 秒内成功退出，并在 stdout 输出非空 UTF-8 token。

`headers` 的值支持 `$user_id` / `${user_id}` 和 `$authorization_token` /
`${authorization_token}`。后两者由 `command_authorization_token_template` 的 stdout 提供。其他 MCP 配置不做
运行时字符串替换。仅使用用户 ID 请求头而不配置取 token 命令时，需设置 `user_scoped = true`。

stdio MCP 始终按 `(user_id, workspace)` 缓存和隔离。远程 MCP 启用 OAuth2、配置 `command_authorization_token_template` 或 `user_scoped = true` 时同样隔离，
各工作区独立续期和回收。其余远程 MCP 由不同用户共享配置相同的连接，使用 `<cache_path>/mcp/server__<sha256>` 作为 MCP roots。
需要访问用户工作区的远程 MCP 应设置 `user_scoped = true`。两种模式均在最后一次成功连接、工具发现或
MCP 工具调用后续期 20 分钟。空闲超时后自动关闭连接，正在连接、发现工具或执行调用时推迟回收。
空闲回收后，当前对话已注册的工具可在下一次调用时重新连接。显式关闭用户连接或关闭服务后，旧工具不能重新建立连接。失败的工具调用不会自动重放。

模型可见的工具名采用 `mcp__<server>__<tool>` 格式，例如 `mcp__filesystem__read_file`。
同一服务的所有工具共用最多 25 字符的 `<server>` 字段。服务字段规范化、截短或与保留的哈希后缀格式冲突时，追加由原始服务名计算的哈希。
工具名需要规范化或完整名称超出 64 字符时，只调整 `<tool>` 字段，并追加由两个原名计算的哈希后缀。
`enabled_tools`、`execution_request_tools` 和 `execution_request_tool_prompts` 的 key 均只匹配 MCP 原始工具名，支持 `*`、`?`、`[abc]`，区分大小写。

`execution_request_tools` 在 `enabled_tools` 筛选后生效，不会启用原本被禁用的工具。
命中的工具会增加必填的 `execution_description` 参数，说明字段不会传给 MCP 服务器。
需要确认时，交互模式通过 `execution_confirmation` 事件等待用户确认，非交互模式立即返回工具错误。

如果同一工具也匹配 `execution_request_tool_prompts` 的 key，会把对应提示词注入工具说明，
并增加 `request_user_confirmation: bool = False` 参数供模型判断。`True` 时请求用户确认，`False` 或省略时直接执行。
只匹配提示词、未命中 `execution_request_tools` 的工具保持普通执行，提示词不会单独启用确认或启用被禁用的工具。

## 内置工具

Xpeech 提供以下内置工具：

| 工具 | 说明 |
|------|------|
| `read_file` | 读取工作区或内置技能目录中的文件内容 |
| `write_file` | 向工作区写入文件 |
| `edit_file` | 编辑工作区内的文件 |
| `list_dir` | 列出工作区或内置技能目录内容 |
| `shell` | 执行 Bash 命令（带显式拦截规则和 bwrap 沙盒） |
| `sleep` | 异步等待指定秒数，`seconds` 为 1 到 30 的整数，适合轮询前短暂等待 |
| `web_fetch` | 使用 requests 抓取网页、Trafilatura 提取正文和评论并输出 Markdown，保留链接和表格；模型可通过 include_images 选择保留图片信息；支持 HTTP 重定向，不启动浏览器、不执行 JavaScript |
| `baidu_search` | 使用百度搜索中文网页，返回标题、链接、摘要；支持条数限制，不支持时间过滤 |
| `bing_search` | 使用必应 RSS 搜索网页，返回标题、链接、摘要；支持条数限制，不支持时间过滤 |
| `create_browser_preview` | 将工作区内目录或单个 HTML 复制到 UUID 预览目录，返回目录 URL 前缀或完整文件 URL |
| `read_doc_file` | 使用 firecrawl-anydoc 读取 Word、PowerPoint、Excel（含旧版和宏格式）、OpenDocument、RTF、EPUB、CSV、PDF，输出 Markdown |
| `send_file` | 向用户发送工作区或内置技能目录中的文件 |
| `fragment` | 空操作；接收一个字符串 `text`，返回空字符串。工具描述要求仅在用户明确要求时调用 |
| `ask_user_question` | 向用户发送表单提问 |
| `list_sessions` | 分页查看当前用户的普通会话和后台执行历史，包含各自的渠道名 |
| `read_session` | 按会话 ID 分页读取历史消息 |
| `feishu_schedule_cron` | 为当前飞书会话创建周期后台定时任务 |
| `feishu_schedule_once` | 为当前飞书会话创建单次后台定时任务 |
| `feishu_schedule_list` | 查看当前用户的定时任务 |
| `feishu_schedule_cancel` | 取消当前用户拥有的定时任务 |

`shell` 已接入本地 dcg 危险命令检查：普通命令直接执行，破坏性文件/Git 操作需要用户确认，系统高危命令直接拒绝；检查失败不执行，也不弹确认。
同时注入模型判断提示词：危险操作、大批量不可恢复的操作或覆盖重要数据时需要用户确认；仅读取的命令无需确认。
模型要求确认或 dcg 返回确认，任一命中就询问用户；dcg 的拒绝和检查错误仍优先处理。
模型调用时必须填写
`execution_description`，说明本次具体要做什么及目的；界面会显示说明和实际执行参数，
执行确认使用独立的 `execution_confirmation` 事件，正文为 `ExecutionConfirmationContext`，用于展示说明、参数和“确认” / “取消”按钮。
按钮通过 `POST /answer` 的 `answer` 表单字段提交纯文本 `confirm` 或 `cancel`。
`ask_user_question` 接收只含 `questions` 题目列表的 `QuestionForm` 对象。
`questions` 包含 1 到 4 道选择题，每道题含 `question`、`header`、`options` 和 `multi_select`。
每题有 2 到 4 个选项，选项含 `label` 与 `description`。`multi_select` 默认为 `false`。
后端在 `question` 事件中发送 `QuestionContext`。Web 一页展示一道题，飞书用分割线依次展示所有题目。
两端都在每道题的选项下方提供选填的「其他补充…」输入框。
Web 和飞书在提交时将答案写成 Markdown 有序列表，每项格式为「题号. 题目 → JSON 对象」。
行首题号从 1 开始，跳过的题省略，后续题保留原题号。`choices` 是所选选项名称的数组，`supplement` 是补充文字。只填补充文字时 `choices` 为空数组。
Web 历史消息从追问的工具结果恢复已选选项和补充文字。

`POST /answer` 必须提交三个表单字段 `answer`、`interaction_id` 和 `interaction_type`。
从原事件的 `context` JSON 字符串中读取 `interaction_id`，将原事件的 `event` 值作为 `interaction_type`，
追问为 `question`，执行确认为 `execution_confirmation`。
Web、飞书等通道可通过 `extra_data` 表单字段附带 JSON 对象字符串。飞书优先读取卡片回调的
`action.value.extra_data`，缺省时读取 `action.form_value.extra_data`。
`/answer` 仅校验附加数据的格式，不将其写入 `PendingAnswer`，也不用于问卷回答或执行决策。
`PENDING_ANSWERS` 同时记录交互 ID 和类型。同一会话内每次交互的 ID 都不同，每个 ID 只能提交一次。
缺少必填字段、ID 为空或类型无效返回 422。交互已结束、重复提交、ID 或类型不匹配返回 409，不影响当前等待的交互。
`POST /answer` 的 `answer` 表单字段直接接收这段 Markdown，模型的工具消息正文与
`tool_call_result.result` 均使用收到的原文。
在 300 秒内收到完全匹配的 `confirm` 才会运行原工具。收到 `cancel` 时取消执行，其他值按格式错误处理。
等待确认不占用工具执行超时；非交互模式下，需要确认的调用会直接拒绝执行，不发起询问。

内置工具和 MCP 工具统一通过 `xpeech/agent/tools/wrappers/__init__.py` 的 `register_tool` 注册。
`register_tool(provider, tool)` 直接注册原函数，传入 `requires_confirmation=ExecutionConfirmationParam()` 时
包装函数根据执行器注入的 `tool_call_request` 构建确认表单，连同确认后要调用的函数一起返回。两者分别是 `ExecutionRequest` 的必填字段 `confirmation` 和 `execution_function`。
`tool_batch.py` 中的 `ToolCallBatch` 在请求携带的表单中加入本次交互 ID，生成交互事件，交由 `AgentLoop.tool_call` 转发。
执行确认使用 `execution_confirmation` 事件，追问使用 `question` 事件。
用户确认后，`ToolCallBatch` 使用表单中的 `arguments` 调用请求携带的 `execution_function`。
执行确认通过同一 `/answer` 接口提交决策。
MCP 通过各 Server 的 `execution_request_tools` 配置启用同样的确认流程；默认 `[]`。

Shell 检查依赖 [Destructive Command Guard（dcg）](https://github.com/Dicklesworthstone/destructive_command_guard)。
本地运行需在 backend 所在环境安装 `dcg` 二进制并放入 `PATH`。
Dockerfile 从 [Gitee 镜像](https://gitee.com/luojiaaoo/destructive_command_guard/releases/tag/v0.16.0)
安装 dcg v0.16.0，支持 x86_64 和 aarch64，并在安装前校验发布文件的 SHA-256；
可通过构建参数 `DCG_VERSION` 指定版本。
Xpeech 仅调用 `dcg test` 检查命令，不需要安装其他 Agent 的 hook，也不会通过 dcg 执行待检命令。
`shell` 包通过 `__init__.py` 导出 `build_shell_tools`，
`tool.py` 负责命令执行，`schema.py` 定义参数和结果。
检查函数 `shell_requires_confirmation` 位于 `xpeech/utils/security/dcg/__init__.py`，由 `registry.py` 注册为确认判断回调。
注册时通过 `partial` 绑定当前工作区，检查进程以该目录为 `cwd`，`HOME` 使用同一工作区的沙盒 home，
`PWD` 同步为工作区路径；不修改后端进程的全局目录或环境。工作区不会作为模型可填写的参数暴露。
检查仍在宿主环境运行，不等同于完整复现 bwrap 的挂载视图（例如独立的 `/tmp` 和只读配置挂载）。
它通过随代码发布的 `xpeech/utils/security/dcg/config.toml` 启用 `core.filesystem`、`core.git` 和 `system`，
并加载同目录的 `agent.yaml` 补充规则。一次 `dcg test` 检查转换为字符串枚举 `ExecutionDecision`：
`allow` 对应 `ALLOW = "allow"`（直接执行），`ask` 对应 `CONFIRM = "confirm"`（用户确认），
`deny` 对应 `DENY = "deny"`（返回“发现高危命令，直接拒绝执行。”）。枚举定义在 `execution_request.py`。
普通递归删除（包括临时目录里的 `rm -rf` 及分离参数、长参数写法）和破坏性 Git 操作需要确认；
关机重启、`init 0/6`、`telinit` 改变运行级别、格式化、`dd` 写设备及 dcg 命中的其他系统破坏操作直接拒绝。
规则按实际可执行命令匹配，普通 `git init`、`echo shutdown` 不会仅因包含关键词而被拒绝。
混合命令采用最严格结果，确认级别的删除不能掩盖后续关机命令。静态检查不推断操作是否符合用户需求，
也不保证识别任意动态脚本内部的行为；文件系统隔离仍由 bwrap 负责。
未安装、检查超过 5 秒、返回格式异常或无法得出明确结论均返回工具错误，不执行、不询问。
非交互模式下，需要确认的调用也会直接拒绝。检查进程忽略继承的 `DCG_*` 环境覆盖，固定使用项目策略。
`SHELL_BLOCK_RULES` 保留 Python/pip 调用规范检查，key 为 `Callable[[str], bool]`，value 为提示词。
判断函数接收命令字符串，返回 `True` 时拒绝执行，并将对应提示作为工具错误返回给模型。
危险命令的确认/拒绝规则统一由 dcg 策略维护。文件系统访问边界由 bwrap 的挂载隔离和只读挂载保证，
Shell 不在宿主机上解析命令路径或拦截 `../`、`..\` 等路径文本。

需要按本次调用决定是否询问时，可在注册代码中通过 `requires_confirmation` 传入
`ExecutionConfirmationParam` 数据类，其 `callback` 和 `prompt` 字段均可选，支持同时配置：

```python
import json

from xpeech.agent.tools.shell import build_shell_tools
from xpeech.agent.tools.wrappers import ExecutionConfirmationParam, ExecutionDecision, register_tool


def check_confirmation(payload: str) -> ExecutionDecision:
    request = json.loads(payload)
    # 仅 pwd 直接执行，其他命令均询问用户。
    return ExecutionDecision.ALLOW if request["command"] == "pwd" else ExecutionDecision.CONFIRM


register_tool(
    provider,
    build_shell_tools(workspace=workspace, skills_loader=skills_loader),
    background=True,
    requires_confirmation=ExecutionConfirmationParam(callback=check_confirmation),
)
```

回调接收 JSON 字符串，例如 `{"command":"pwd","execution_description":"查看当前目录"}`。
`execution_description` 与原工具参数位于同一层，仅包含调用时提供并通过参数模型校验的字段，
不补入未提供的默认参数。回调支持同步函数或 `async def`：返回 `ExecutionDecision.CONFIRM` 时询问用户，
返回 `ExecutionDecision.ALLOW` 时继续检查模型判断（如配置了提示词）；返回 `ExecutionDecision.DENY` 时直接拒绝，提示“发现高危命令，直接拒绝执行。”，
不发出 `question` 事件；回调和提示词均未配置时每次都询问。回调抛出异常、超时或返回其他类型时，
按工具错误返回，原工具不会执行。

回调必须返回枚举成员；旧的布尔值、`None` 和普通字符串均作为类型错误处理，不会执行工具。

`ExecutionConfirmationParam.prompt` 用于向模型注入是否需要确认的判断提示词，也可与回调组合：

```python
register_tool(
    provider,
    tool,
    requires_confirmation=ExecutionConfirmationParam(
        callback=check_confirmation,
        prompt="删除文件或向外部发送消息时需要用户确认，读取信息时无需确认。",
    ),
)
```

配置 `prompt` 时会在工具说明中加入提示词，并增加由模型填写的 `request_user_confirmation: bool = False` 参数。
回调返回 `CONFIRM` 或模型填写 `request_user_confirmation=True`，任意一方命中就请求用户确认；
两者均不要求确认时直接执行。回调返回 `DENY` 始终优先拒绝；即使模型要求确认，也必须执行回调检查。
`request_user_confirmation` 不会传给原工具或 MCP 服务器，也不会显示在确认卡片的执行参数中。
此参数仅在配置了 `prompt` 时新增。只需一种判断规则时，仅填写 `callback` 或 `prompt` 即可。

非交互模式下，本轮动态提示词的 `<execution_mode>` 段包含“当前处于非交互模式。”，计入“用户上下文”。
`ask_user_question` 和每次都需要确认的工具在工具说明中标明非交互模式下不可用。
按调用判断是否需要确认的工具会说明，非交互模式下只能执行无需用户确认的操作。内置工具和 MCP 工具共用这套说明。
`not_interactive` 不参与工具注册和技能加载。Agent 循环在调用工具时将其传给 `ToolExecutor`。
非交互模式下，执行器收到 `ExecutionRequest` 或 `QuestionRequest` 时立即返回 `success: false`，
不等待用户输入，也不启动待确认的操作。无需用户输入的调用正常执行，包括后台等待和文件发送。

直接执行时会移除 `execution_description`、`execution_title` 和 `request_user_confirmation`，仅把原工具参数传给原函数。
MCP 工具通过 `conf.toml` 的 `execution_request_tools` 选择需要确认的工具，
并通过 `execution_request_tool_prompts` 配置模型判断提示词；未匹配提示词时每次都询问。
非交互模式下，这些工具仍可注册和搜索，实际需要确认的调用会被拒绝。

工具文本结果超过 `[tool].max_result_chars`（默认 10,000）时不会丢弃尾部内容：完整结果会以
文本文件保存到当前用户 workspace 的 `tool-results/`，工具消息返回原始内容前缀、总字符数和
相对文件路径。该阈值统一用于内置工具和 MCP 工具。`read_file` 是例外：执行器不会
把它的结果再次保存到 `tool-results/`；它会在返回内容超过该阈值时直接拒绝读取并提示缩小范围，
避免读取超长结果文件时再次生成结果文件。

`[tool].max_tool_timeout` 默认 300 秒，是每次工具调用的最终兜底上限。Shell、MCP 和网页抓取等
工具会先应用各自的执行或网络超时；触及兜底上限时，执行器取消该调用并把失败结果返回 Agent。
工具通过抛出异常报告失败，统一执行器将其转换为带 `tool_call_id` 和 `success: false` 的结果。
MCP 的错误标志、连接失败、超时和服务端取消均按此处理；百度搜索沿用依赖库行为，返回空结果仍算成功。
文件编辑因匹配不唯一而未执行、提问等待超时也会标记失败；arXiv 批量下载部分成功时仍返回成功结果及失败项提示。
Shell 命令默认 120 秒超时，可在单次调用中通过 `timeout_ms` 指定，最大 240,000 毫秒；
超时后会终止命令及本次沙盒内的所有子进程，并把已产生的输出和超时状态返回 Agent。

### 耗时工具与 wait_tool

`xpeech/agent/tools/postprocess.py` 中的 `PostProcessRequest` 表示需要 Agent 主循环二次处理的工具结果。
每次模型响应中的工具调用由一个 `ToolCallBatch` 并发处理，负责等待用户答复、后台任务交接和取消清理。
`tool_messages.py` 中的 `ToolMessages` 负责写入上下文和本轮归档，并生成 `tool_call`、`send_file` 和 `tool_call_result` 事件。
五种请求都直接继承 `PostProcessRequest`。`ToolCallBatch` 为 `ExecutionRequest`（执行确认）、`QuestionRequest`（追问）、`YieldRequest`（登记后台任务）和 `WaitRequest`（查询后台任务）分别调度协程。`SendFileRequest`（发送文件）和普通工具结果直接交给 `ToolMessages`。
只有执行确认和追问需要等待用户答复。同一会话一次只等待一个答复，收到答复或超时后才展示下一项。确认后的工具执行不占用答复位置。等待答复期间，其他工具结果仍按完成顺序写入历史并推送。
`ToolExecutor.execute()` 为每个调用创建一个 `execute_one` 任务。参数校验和确认通过后，包装函数开始计算本次调用的首次等待时间。
工具在窗口内完成时直接返回原结果。超过窗口时，`YieldRequest` 将同一个任务交给 `AgentLoop`，
由 `wrappers/background.py` 写入运行状态并返回任务 ID。确认后执行的工具也使用相同的等待机制。
同一批任务可并行等待。转入后台时不会重新启动工具或重置执行超时。
`ToolExecutor.execute` 必须显式传入 `not_interactive` 和 `allow_background`。`AgentLoop` 传入当前交互模式和 `allow_background=True`，记忆整理传入 `not_interactive=True` 和 `allow_background=False`，等待工具执行完成。`execute_function` 专用于用户确认后的执行，始终允许工具转入后台。只有注册了 `background=True` 的工具才能提前返回。用户和会话 ID 用于定位后台结果。
`wait_tool` 返回 `WaitRequest`，主循环在独立协程中使用当前 `user_id` 和 `session_id` 调用 `wait_for_task` 查询状态文件。
模型只需提供任务 ID 和可选的等待时间。首次登记成功和后续等待时任务尚未完成，均由主循环调用 `running_receipt(task_id)` 生成 JSON 文本，并在执行结果中设置 `background_task_id`。

网页抓取（`web_fetch`）和文档读取（`read_doc_file`）只在前台执行，直接等待结果。
Shell、百度搜索、必应搜索、arXiv 搜索和下载支持 `yield_time_ms`，指定本次最多等待的毫秒数，初次调用默认 10,000 毫秒。
初次调用和 `wait_tool` 均只接受整数，最小值为 1,000 毫秒（1 秒）。上限为 `[tool].max_tool_timeout` 换算成毫秒后向下取整的值，默认等待时间也受此上限约束。
全局超时不足 1 秒时，等待参数只允许 1,000 毫秒，执行器仍按实际配置提前终止调用。
需要确认时，先完成审批再启动工具。确认后的工具可以返回普通结果或通过 `YieldRequest` 转入后台。返回其他 `PostProcessRequest` 时抛出 `TypeError`，后台执行时将该错误保存为失败结果。
等待时间不改变 Shell 的 `timeout_ms` 或全局执行上限。
MCP 工具直接等待调用完成，受服务的 `tool_timeout` 和全局执行上限约束。平台不向 MCP 工具注入 `yield_time_ms`，也不将调用转入后台。

工具在等待窗口内结束就直接返回结果。否则返回包含 `"status": "running"` 和 `task_id` 的 JSON 文本。
此时 `tool_call_result` 额外包含 `background_task_id`，其值为同一任务 ID。`success: true` 表示回执已返回。
Web 和飞书根据该字段显示“已转入后台执行”或“仍在后台执行”。最终结果不带该字段，按 `success` 展示。
模型可先做其他工作，再调用 `wait_tool(task_id="…", yield_time_ms=30000)`。该工具默认等待 30,000 毫秒，
任务已完成时立即返回。等待窗口结束时，仍在运行的任务沿用原 ID。若本次查询先触发全局工具超时，可用原 ID 再次查询，原任务的截止时间保持不变。
任务结束后返回原工具结果或错误，不重复截断结果。可在同一批中并行等待不同任务。
已登记的后台任务在本轮结束、异常、停止或断开后继续执行，尚未登记的调用随本轮取消。

后台任务的状态和结果按用户、会话缓存在
`<cache_path>/background-tool-results/<user_id>/session=<session_id>/<task_id>.json`。
`[path].cache_path` 默认为 `data/cache`。结果目录与沙盒的 `tmp` 目录并列，只有 backend 读写，沙盒内不可见。
Compose 默认不挂载缓存目录，各 backend 副本使用各自的缓存。容器重建、清理缓存或用户被路由到其他副本后，
原任务 ID 可能无法查询。升级后不再读取旧会话目录中的后台结果。

backend 先通过 `LockedFile` 创建含 `running` 状态和截止时间的文件，再返回任务 ID。创建失败时继续在前台等待原调用。
任务完成后将成功状态和工具输出或错误原子写回同一文件。`wait_tool` 立即读取一次状态文件，
任务仍在运行时，轮询间隔依次为 160、320、640、1,000 毫秒，之后保持 1,000 毫秒，且不超过本次剩余等待时间。
进程异常退出留下的 `running` 状态超过截止时间后，查询返回错误。截止时间从创建状态文件起按 `max_tool_timeout` 计算，
仅用于识别过期状态，不延长原工具的执行时间，也不限制已完成结果的保留时间。

只有转入后台的调用才写入这个目录。超长文本的完整内容仍保存在用户工作区的 `tool-results/YYYY-MM-DD/`，
后台结果文件保留截断后的文本和完整文件的相对路径。

缓存没有自动过期时间。`/clear` 和 `/new` 不取消后台任务，也不删除缓存。
缓存仍在时，同一用户在同一会话中可凭原 `task_id` 跨轮次读取结果。
后台只保存可重复读取的文本、消息列表或错误。已转入后台的任务返回任何 `PostProcessRequest` 都会记为失败。
发送文件和问卷工具只在前台执行，由 `AgentLoop` 分发事件，`wait_tool` 不触发这些操作。
运行中的任务依赖原 backend 进程，重启后不会恢复执行。
调用方每次请求 `/chat_sync` 时应生成新的 `session_id`，模型应在返回前读取所需结果。

注册时通过 `register_tool(provider, tool, background=True)` 启用后台等待，默认关闭。
注册前检查原工具的返回类型注解。如果声明返回 `PostProcessRequest` 或其子类（含联合类型中的分支），
注册时会抛出 `ValueError`。缺少注解或注解与实际结果不符时，后台写入前仍会检查实际返回值。
启用后，模型可在每次调用时通过 `yield_time_ms` 指定等待时长，省略时默认等待 10,000 毫秒。
`register_tool` 统一调用 `wrap_tool` 应用这些选项。同时传入 `requires_confirmation` 时，包装函数先检查是否需要确认，获准执行后才启动等待计时。
MCP 工具通过 `mcp_schema` 传入远端定义，通过 `defer_loading` 指定延迟加载。
工具参数模型及其嵌套的 Pydantic 模型统一使用字段名，禁止设置 `alias`、`validation_alias`、
`serialization_alias` 或 `alias_generator`。`register_tool()` 在入口统一检查一次，发现上述配置会抛出 `ValueError`。
直接调用 `wrap_tool()`、`as_tool()` 或底层 Provider 注册方法会跳过别名检查。
开启后台等待时已有 `yield_time_ms`、
开启确认时已有 `execution_description`、`execution_title` 或 `request_user_confirmation`，均在注册时抛出
`ValueError`，指出工具名和冲突参数。内置工具与 MCP 工具使用相同规则。

### 工具安全

- **统一路径解析**：配置文件中的路径在加载时按 backend HOME 展开并转为绝对 `Path`；工作区文件 API/内置模型工具的路径参数保持字符串，在入口按当前工作区和沙盒 HOME 解析成绝对 `Path`，内部函数只接收 `Path`，不再兼容 `str | Path`。用户的 `~` 指向 `<workspace>/home`，`~用户名` 不会按 backend 账户展开；内部工作区 `Path` 通过 `resolve()` 规范化，不展开 backend HOME。MCP 参数按服务端协议透传，不根据字段名猜测本地路径。文件工具默认限制在工作区内，读取类操作可额外访问内置技能目录；Shell 文件系统访问由 bwrap 限制
- **预览目录隔离**：`create_browser_preview` 只能复制当前会话工作区内的目录或 HTML，每次写入 `<browser_preview_path>/<uuid>/`，请求子路径不能越出对应 UUID 目录
- **进程沙盒**：Shell 命令和 stdio MCP 通过 bubblewrap 运行，工作区可读写，内置技能目录只读挂载，系统运行时路径只读挂载，临时目录按用户映射到缓存，工作区父目录使用 tmpfs 隔离；每个进程沙盒使用独立 PID 命名空间，仅保留 `CAP_DAC_OVERRIDE`，让 root 能访问挂载目录的内容；只读挂载仍禁止写入
- **依赖安装隔离**：Shell 工具首次使用时自动创建 `<workspace>/.venv`；项目 Python 依赖进入当前工作区虚拟环境，`uv tool install` 和 `npm install -g` 安装到 `<workspace>/home`，不会在会话间共享可写状态
- **系统高危命令拒绝**：dcg 拒绝关机重启、`init`/`telinit` 切换运行级别、格式化及写设备等高危操作，不弹确认
- **危险命令检查**：递归删除及破坏性 Git 操作由 dcg 返回确认；非交互模式直接拒绝，检查失败也不执行
- **Python/pip 调用检查**：继续拦截直接执行 `python` / `pip`，要求通过 uv 运行

### 沙盒

共享沙盒封装位于 `xpeech/utils/security/sandbox/`，供 Shell 和 stdio MCP 使用。
Shell 命令会在 bwrap 进程沙盒中执行：

- 每个用户工作区会绑定为可读写目录，并作为命令工作目录；该用户的多个会话共享此工作区。
- 进程沙盒启用 `--unshare-pid`，通过 `--cap-drop ALL --cap-add CAP_DAC_OVERRIDE` 仅保留文件访问权限绕过能力；其他工作区的进程不可见，也不保留挂载、切换用户等操作所需的 Linux capabilities。
- 每个 Shell 沙盒由 bwrap 的 `--unshare-net` 创建独立网络命名空间；启动器确认 bwrap 已完成 loopback 初始化后，再由 slirp4netns 配置出站 TCP/UDP 网络，避免两者同时配置 loopback。网络就绪后才启动命令。不转发入站端口，并禁止通过 slirp 网关访问宿主机的 loopback。不同工作区沙盒的 `localhost`、监听端口和抽象 Unix socket 相互隔离，同一工作区的命令共享网络。
- bwrap 同时启用 `--unshare-ipc`，隔离 System V IPC 和 POSIX 消息队列；`/dev/shm` 随私有 `/dev` 隔离。相同用户的调用仍共享工作区，因此工作区内文件和文件型 Unix socket 可以共享。
- 出站 NAT 不限制公网或局域网目标；如果要阻止访问宿主机非 loopback 地址或其他内网服务，需要额外配置出口防火墙。允许外网也意味着可以通过外部服务间接交换数据。
- 命令正常结束后，后台进程可在同一沙盒内继续运行。超时或取消会终止该命令的进程组，沙盒空闲回收时清理剩余后台进程，工作区文件仍保留。
- 内置技能目录以只读方式挂载，便于读取技能脚本和资源。
- `/tmp` 绑定到 `cache/tmp/<user_id>`，复用指纹记录挂载路径，忽略该目录的设备号和 inode。工作区父目录使用临时文件系统隔离，避免命令看到其他用户数据。
- `/usr`、`/bin`、`/lib`、证书和 DNS 配置等系统路径以只读方式挂载，提供基础运行环境。
- `HOME` 会指向当前会话的 `<workspace>/home`；路径参数中的 `~` 也会解析到这个目录。
- `PATH` 会优先包含当前 HOME 下的 `.local/bin`、`.npm-global/bin` 和 `go/bin`，`uv tool install`、`npm install -g`、`go install` 的命令只在当前工作区持久化。
- `sandbox_home_path` 指定公共 HOME 配置源目录（默认为 `assets/sandbox-home`）；其中的所有文件都会保留相对路径，通过 bwrap 只读映射到每个 HOME。

`build_sandbox_command(..., network_isolation=True)` 返回 `SandboxCommand`，其中 `args` 是启动参数，`fingerprint` 用于判断能否复用沙盒。默认开启网络隔离，通过 Python 标准库启动器协调 bwrap 和 slirp4netns；设为 `False` 时直接运行 bwrap，共享宿主机网络，同时保留文件系统、进程、IPC 和 HOME 隔离。Shell 使用默认值；stdio MCP 显式关闭网络隔离，可访问宿主机的 `localhost` 服务，仅依赖 `bwrap` 和 `bash`。

Shell 的运行环境还需要 `slirp4netns`，Docker 镜像已安装；缺少依赖或网络初始化失败时拒绝启动，不会自动退回共享网络。Linux 必须允许创建所需命名空间，并提供 `/dev/net/tun`；Docker 中以 root 运行时还需要 `SYS_ADMIN` 和 `NET_ADMIN`（Compose 已为 backend 配置权限和设备映射）。不再依赖 RootlessKit、`uidmap`、`/etc/subuid` 或 `/etc/subgid`，也不再通过外层用户命名空间重映射 backend 的 UID/GID；root 按原身份进行 bwrap 挂载，普通用户由 bwrap 自行创建用户命名空间。Shell 的 `/etc/resolv.conf` 使用只读的私有配置，指向 slirp DNS `10.0.2.3`，以兼容宿主机 loopback DNS；stdio MCP 仍只读挂载宿主机的 DNS 配置。沙盒退出、启动失败或启动器终止时，网络辅助进程也会回收。

Shell 工具首次运行时会在工作区内执行 `uv venv .venv`，为该工作区创建独立 Python 环境。
Python 命令必须通过 `uv run python ...` 启动，直接执行 `python` / `pip` 会被安全检查拦截。
沙盒内设置了 `PIP_REQUIRE_VIRTUALENV=true` 和 `UV_PROJECT_ENVIRONMENT=<workspace>/.venv`，确保项目 Python 依赖安装进入当前工作区的 `.venv`。
同时设置 `UV_CACHE_DIR=<workspace>/home/.cache/uv` 和 `NPM_CONFIG_PREFIX=<workspace>/home/.npm-global`，让 uv 缓存、uv tool 工具和 npm 全局工具都保留在当前会话 HOME 内。
Go 的 `GOPATH`、`GOMODCACHE` 和 `GOCACHE` 分别指向 `<workspace>/home/go`、`<workspace>/home/go/pkg/mod` 和 `<workspace>/home/.cache/go-build`，依赖、安装的命令和编译缓存均保留在当前工作区。

如果 `npx` 来自 nvm 或真实用户 HOME 中的 Node 安装，沙盒默认看不到它；需要把 Node/npm/npx 安装到 `/usr`、`/bin`、`/opt` 等沙盒可见路径，或在沙盒内通过可见的 npm 安装全局工具。

## 开发

```bash
uv sync
uv run pytest
```

Go 第三方库集成测试需要联网，会在真实沙盒内下载并校验 `github.com/google/uuid v1.6.0`，随后关闭模块代理，使用缓存交叉编译 Windows x64、Linux x64 并运行本机程序：

```bash
XPEECH_TEST_GO_NETWORK=1 uv run pytest tests/test_sandbox.py -k go_cross_compiles
```

独立网络沙盒无法访问宿主机的 `127.0.0.1` 代理；运行联网测试时，需取消此类 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY`（含小写变量），或改用沙盒可访问的代理地址。

如果需要检查配置是否能读取：

```bash
uv run python -c "from xpeech.config.settings import settings; print(settings.model_dump())"
```

### 内置 Office 技能来源与更新

[office 技能](xpeech/agent/skills/buildin/office/SKILL.md) 移植自 DeepSeek Harness 的 `packages/skill/skill-office/assets/office/SKILL.md`（MIT）。更新时对照上游 `master` 分支的技能和文档工具。Xpeech 通过现有 `shell` 调用技能目录中的 `scripts/office.py` 执行选页和选区渲染、格式转换、公式重算及定点编辑，依赖按需加载到工作区。 [上游 Office 技能](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/skill/skill-office/assets/office/SKILL.md) · [上游文档工具](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/document/tool-document/README.md)

## Web 客户端

Web 客户端基于 React 和 Ant Design X，使用 FastAPI 认证代理访问 Agent API，
并通过 SQLModel 将用户与登录会话保存到共享 PostgreSQL 数据库。

![Xpeech Web 客户端](screenshot/PixPin_2026-08-25_10-44-39.jpg)

登录后的管理员可从页面右上角的“设置”下拉框进入“数据大屏”，也可通过 `/api/statistics`、`/api/statistics/timeseries`、
`/api/statistics/users`、`/api/statistics/sessions` 和 `/api/statistics/records*` 查询统计数据。
Web 服务会签发短期内部 JWT，将请求及全部查询参数转发到后端对应的 `/statistics*` 接口。
普通用户不会显示大屏入口，直接访问统计代理也会返回 403。

首次运行前构建前端：

```bash
cd xpeech/subapp/channel/web_client/frontend
npm install
npm run build
```

用户与登录会话数据库由 `conf.toml` 的 `[database]` 配置。登录 Cookie 名称由
`web_client.cookie_name` 配置，默认为 `xpeech_session`；同一 IP 上运行多个独立 Web
实例时，应为每个实例配置不同的名称（如 `xpeech_session_7939`），避免不同端口之间覆盖 Cookie。

在 `conf.toml` 的 `[web_client]` 下设置 `copyright_text`，可在登录卡片底部显示带版权图标的署名，
例如出品方或产权方。所有 Web 通道的登录页共用此配置，支持换行，留空时隐藏署名。

普通登录页面与嵌入页面共用聊天工作区，均支持新建会话、查看历史消息及选中历史会话续聊；
PC 显示历史侧栏，窄屏使用历史抽屉。已打开会话切换时仅隐藏，回复继续运行，历史菜单显示加载状态；
每次回复使用一条会话专属 WebSocket，完成后关闭，不为空闲会话保留连接。独立页面继续使用账号登录，
嵌入页面继续使用 JS 注入 JWT。

Web 登录入口支持按 channel 定制系统名和推荐问题列表。在 `conf.toml` 中添加：

```toml
[[jwt.channels.web_client.allow_extra_channels]]
channel = "crm"
system_name = "客户服务助手"
recommended_questions = ["如何查询客户资料？", "帮我整理本周的跟进计划"]
organization_filter = ["公司/销售/", "公司/客服/"] # 可选，省略或 [] 不限制组织

[jwt.channels.crm]
secret_key = "replace-with-a-distinct-crm-secret-of-at-least-32-characters"
```

访问 `http://localhost:7939/?channel=crm` 后，登录页、登录后的系统名称和浏览器标签页
都显示「客户服务助手」，新会话欢迎区使用对应的推荐问题，点击问题可填入输入框。
推荐问题列表为空时不显示推荐问题；未指定 channel 时始终使用默认系统和推荐问题。
仅允许白名单中已配置独立 JWT 密钥的自定义 channel，不能指定 `internal`、`feishu`
或未配置的通道。每个 channel 只能出现一次。

`organization_filter` 按组织字符串前缀匹配，命中任意一项即可访问，前缀不能为空或纯空白。
组织通过 `[extra_user_info].command_extra_user_info_template` 按用户 ID 在服务端查询；配置了组织限制时，
查询未启用、失败、结果为空或不匹配都会拒绝访问。账号密码登录、OAuth2 登录和已有 Web
会话请求均执行校验，管理员也需匹配组织。该配置不限制使用业务 JWT 的嵌入模式。

channel 通过页面 URL 选择，账号密码、OAuth2 扫码和 OAuth2 链接登录都会将选择绑定到
服务端登录会话。登录成功后地址保留 `channel`，刷新页面按 URL 加载系统名和推荐问题；
OAuth2 链接登录通过授权 `state` 找回服务端保存的 channel，回跳时恢复对应 URL 参数。
转发给后端的 JWT 使用该 channel 的 `kid` 和密钥，聊天、文件、问答与历史记录均跟随
会话 channel。已有其他 channel 的登录状态时，需要在目标登录页重新登录。
`channel` 与 `embed` 参数互斥；嵌入模式必须通过 `embed.js` 的 JS/JWT 认证流程接入，
不能通过登录页的 channel 参数建立嵌入认证，详见 [嵌入接入文档](xpeech/subapp/channel/web_client/README.md)。

Web 原始事件历史由 `web_client.session_history_path` 配置，默认为
`data/web_client/session_history`，按用户 ID 分目录、按 `channel + session_id` 命名 YAML 文件；
`web_client.max_history_days` 默认为 30，控制这类文件的保留天数。该目录与 Agent 的
`path.session_history_path` 模型消息历史相互独立。

### OAuth2 登录

Web 客户端支持同时配置多个 OAuth2 登录服务商。每个服务商必须配置 `authorization_code`（授权码）
或 `device_code`（设备授权）子表之一。同时配置两个子表或缺少子表时，服务启动会报错。
[RFC 6749 §4.1](https://datatracker.ietf.org/doc/html/rfc6749#section-4.1) · [RFC 8628](https://www.rfc-editor.org/rfc/rfc8628.html)

登录页显示“账号密码”和各已配置服务商的标签页。授权码默认显示授权链接，设备授权默认显示二维码。
可在服务商配置中用 `display_type = "link"` 或 `display_type = "qrcode"` 覆盖默认样式。
授权码流程默认使用 PKCE S256 和 `state`，授权链接有效期为 5 分钟。[RFC 7636](https://www.rfc-editor.org/rfc/rfc7636.html)
扫码后由扫码设备的浏览器访问回调，
原页面轮询登录状态。二维码下方的“打开授权链接”按钮会在当前页面发起新的授权码登录，
完成后通过回调返回 Web 首页，与链接登录的行为一致。
当授权码服务商的 `display_type = "link"` 时，未登录用户可以通过
`/?oauth2provider=<服务商键>` 直接进入授权流程，跳过登录界面。参数与配置字典中的键精确匹配，
区分大小写。参数缺失或不匹配时仍显示普通登录页。以下链接对应 `[web_client.oauth2.feishu]`：

```text
https://assistant.example.com/?oauth2provider=feishu
```

页面会先创建一次性 OAuth2 授权链接，再将当前页面重定向到服务商授权页；创建失败时会显示
错误信息和重试按钮。

切换到二维码或链接登录标签页时，页面自动生成二维码或授权链接并开始轮询，同时显示有效倒计时；
倒计时结束或服务端返回已失效时停止轮询，不自动刷新，并提供手动刷新按钮，避免空闲标签页持续产生轮询负载。
设备授权服务商的 `oauth2provider` 参数会预选对应标签页。
Web 登录、`/feishu-auth` 和飞书 CLI 的设备授权优先使用服务商返回的完整授权链接
`verification_uri_complete`。链接必须是带主机名且无用户凭据的 HTTPS 地址，并且与普通验证地址不同。
完整链接可用时只显示链接或二维码。完整链接缺失或无效时，使用普通验证地址 `verification_uri`，
同时显示 `user_code`，由用户在服务商页面填写。两种方式都不可用时，发起授权的接口返回 HTTP 502。
扫码模式将选用的链接编码为二维码。二维码下方的“打开授权链接”按钮和链接模式的登录按钮均在新标签页打开授权页。
Web 后端通过轮询服务商的 token endpoint
确认授权结果，并在原页面创建登录会话。请求有效期和最低轮询间隔由服务商返回。

### 登录提示词注入

Web 客户端默认根据入口随机 `state` 从 Redis 读取内容并填入聊天输入框。
账号密码、授权码和设备授权登录均支持。Compose 已包含 `redis:7.4-alpine`
服务及带密码认证的健康检查；Web 服务等待 Redis 就绪后启动。Redis 关闭 RDB 和 AOF
持久化，重启后提示词会清空。Redis 仅通过容器内网访问，默认监听并 `expose` 端口
`6379`（Redis 默认端口），不映射宿主机端口。Redis 服务的启动参数在 `.env` 中配置，参见 `.env.example`：

```sh
cp .env.example .env
```

在 `.env` 中设置 `REDIS_USERNAME` 和 `REDIS_PASSWORD`（默认值均为 `xpeech`），
仅用于启动 Redis 服务。其使用默认端口 6379，仅在容器内网暴露，无需配置。
Web 客户端仅从 `conf.toml` 读取连接配置和账号密码，
Compose 将该文件挂载到 `/app/conf.toml`，不向 Web 客户端传递 Redis 环境变量。
两处的账号密码须保持一致。使用外部 Redis 时修改以下连接参数；内置 Redis
不启用 TLS，`ssl = true` 仅用于连接外部 TLS Redis：

```toml
[redis]
host = "redis"
port = 6379
db = 0
username = "xpeech"
password = "replace-with-a-database-password"
ssl = false
timeout = 10.0
```

调用方通过无需认证的 `POST /api/auth/inject-prompt` 传入内容，服务端在写入时自动生成随机 `state`：

```sh
curl -X POST 'http://localhost:7939/api/auth/inject-prompt' \
  -H 'Content-Type: application/json' \
  -d '{"user_prefix":"请根据客户资料回答问题"}'
```

成功返回 HTTP 201：

```json
{"state":"fR7p2mN9kL4qT8vXmN2cR9sW6jH0aB5dZ1oU3eG8yK4","expires_in":60,"login_url":"/?state=fR7p2mN9kL4qT8vXmN2cR9sW6jH0aB5dZ1oU3eG8yK4"}
```

返回的 `login_url` 为相对 URL，基于 Web 客户端地址打开，登录后内容会直接填入输入框，
用户可编辑后发送。调用方只需提供非空文本 `user_prefix`，有效期固定为 60 秒（`expires_in`）。服务端使用 32 字节安全随机数生成 `state`，遇到已有 key 时重新
生成，不覆盖原内容。服务启动后即可通过 API 写入和获取内容，无需额外开启配置。

服务端使用 Redis `GETDEL` 原子读取并删除 key（需要 Redis 6.2+），并去除文本首尾空白。
同一 `state` 只可消费一次；不存在、已过期、已消费或空白值返回 404，读取失败返回 502，
超时返回 504。`state` 长度为 16～128 个字符，并须匹配 `^[A-Za-z0-9._~-]+$`。

使用账号密码登录或在登录页手动选择登录方式时，可以直接访问：

```text
https://assistant.example.com/?state=fR7p2mN9kL4qT8vX
```

需要直接进入指定 OAuth2 服务商时，同时传入 `oauth2provider`：

```text
https://assistant.example.com/?oauth2provider=feishu&state=fR7p2mN9kL4qT8vX
```

账号密码、授权码扫码和设备授权登录成功后，Web 客户端使用当前地址中的 `state` 请求提示词。
授权码链接登录由回调恢复原始入口 `state`，将它带回 Web 首页。授权码请求使用独立生成的 OAuth2 `state`，
入口 `state` 原样保存在授权码登录记录中并用于 Redis 查询。

Web 客户端在登录成功后通过受认证的 `GET /api/auth/inject-prompt?state=...` 读取内容，
并从地址栏移除 `state`。内容经当前标签页的 `sessionStorage` 暂存，填入当前活动会话的
输入框后立即清除暂存；若输入框已有草稿，注入内容置于草稿前并以空行分隔。用户可以编辑、
删除或直接发送，消息气泡和实际发送内容一致。页面不显示额外卡片，不自动发送，也不在
发送时隐藏拼接任何前缀。每个 Redis key 只可读取一次。

### OAuth2 配置

```toml
[web_client.oauth2.feishu]
provider_name = "飞书"
# display_type = "link" # 授权码默认 link，可改为 qrcode。
client_id = "your-client-id"
client_secret = "your-client-secret"
token_url = "https://open.feishu.cn/open-apis/authen/v2/oauth/token"
userinfo_url = "https://open.feishu.cn/open-apis/authen/v1/user_info"
scopes = ["contact:user.base:readonly", "contact:user.employee:readonly"]
user_id_claim = ".data.employee_no"
username_source = "oauth2"
username_claim = ".data.name"
token_auth_method = "client_secret_post"

[web_client.oauth2.feishu.authorization_code]
authorization_url = "https://accounts.feishu.cn/open-apis/authen/v1/authorize"
redirect_uri = "https://chat.example.com:7939/api/auth/oauth2/callback"
use_pkce = true
```

飞书示例使用工号 `employee_no` 作为用户 ID，应用需开通 `contact:user.employee:readonly` 权限。
请将示例中的内网回调地址替换为实际部署地址，并在飞书应用中登记相同的地址。
相同 `user_id` 已存在时原子更新用户名。用户名在创建和更新入口均须非空。

`username_source` 默认 `"oauth2"`，此时必须配置该服务商的 `username_claim`，对 OAuth2 userinfo JSON 求值。设为 `"extra_user_info"` 时，改用 `[extra_user_info]` 的 `command_extra_user_info_template` 和 `username_claim`；原服务商下的 `username_claim` 可删除。姓名和组织共用按用户缓存 1 小时的查询结果，未传 `senderName` 的嵌入聊天也使用这套姓名配置。

用户名提取失败或结果为空时，使用 `[web_client]` 下所有 OAuth2 服务商共用的可选固定值 `fallback_username`（不是 jq 表达式）；未配置该值则登录失败。`fallback_username` 不能是空字符串或纯空白。最终用户名去除首尾空白并截取前 64 个字符。

例如，从额外用户信息提取名称，取不到时使用固定名称：

```toml
[extra_user_info]
command_extra_user_info_template = "curl --fail --silent 'https://directory.example/userinfo?user_id=${user_id}'"
username_claim = ".data.name"

[web_client]
fallback_username = "Unknown"

[web_client.oauth2.feishu]
username_source = "extra_user_info"
```

`user_id_claim` 始终对 OAuth2 userinfo JSON 求值；两个 `username_claim` 分别对各自来源的 JSON 求值，均使用
[jq](https://jqlang.github.io/jq/manual/) 查询，例如 `".data.employee_no"` 或
`".data.items[0].id"`。

每个服务商在 `[web_client.oauth2.<服务商键>]` 中配置共用字段，包括凭据、`token_url`、`userinfo_url` 和用户名来源。
授权码专用字段放在 `.authorization_code` 子表，设备授权专用字段放在 `.device_code` 子表。
配置服务商后即启用登录。停用时注释或移除该服务商的主表和子表。`provider_name` 用于登录页显示。
`GET /api/config` 的 `oauth2` 字段按键返回已配置的服务商，`POST /api/auth/oauth2/qr` 通过 `provider_key` 选择服务商。
授权码服务商配置为 `qrcode` 时，登录页点击“打开授权链接”会在请求中传入 `direct_login: true`，
使回调直接创建登录会话并跳转到首页。扫码请求省略该字段，默认由原页面轮询完成登录。

授权码登录需要在 OAuth2 服务商后台将 `redirect_uri` 注册为回调地址。OAuth2 鉴权成功后，服务端用
`user_id_claim` 提取用户 ID，查找本地账号。账号不存在时自动创建普通用户，已有账号直接复用。
登录时检查账号是否停用，并使用原有的数据库登录会话和有效期 7 天的 HttpOnly Cookie。
若服务商要求 HTTP Basic 方式提交客户端
密钥，可将 `token_auth_method` 改为 `client_secret_basic`。额外的授权参数可通过
`extra_authorization_params = { prompt = "login" }` 配置。

飞书设备授权沿用上面的 `[web_client.oauth2.feishu]` 主表，将 `authorization_code` 子表替换为以下配置。
设备授权地址与 `lark-cli-auth` 调用的 [飞书令牌服务](xpeech/subapp/lark_token_manager/app.py) 一致。

```toml
[web_client.oauth2.feishu.device_code]
device_authorization_url = "https://accounts.feishu.cn/oauth/v1/device_authorization"
```

使用设备授权时，先在服务商后台为客户端启用 Device Authorization Grant，并在 `.device_code` 子表中配置
`device_authorization_url`。该地址和服务商主表中的 `token_url`、`userinfo_url` 均使用 HTTPS。公共客户端可在
服务商主表中设置 `token_auth_method = "none"` 并省略客户端密钥。全部服务商使用设备授权时，可关闭公网反代上的
`/api/auth/oauth2/callback`；混合部署时，参与授权码登录的浏览器仍需能访问回调地址。
完整示例见 [conf.toml.example](conf.toml.example)。

启动命令统一见[启动](#启动)章节。打开 `http://127.0.0.1:7939` 即可访问。
新数据库的初始管理员为 `admin` / `admin123456`；
