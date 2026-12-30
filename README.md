<p align="center">
  <img src="xpeech-logo.png" alt="Xpeech Logo" width="220">
</p>

<h1 align="center">Xpeech</h1>

![Xpeech screenshot](screenshot/image.png)

Xpeech 是一个基于 FastAPI 的 Agent 服务。它提供一个 `/chat` 接口，可以接收文本、图片和文件，调用大模型生成流式回复，并在需要时调用工具完成任务。

适合用来快速启动一个可扩展的 AI Agent API 服务。

## 功能

- 提供 HTTP API 和 SSE 流式响应
- 支持文本、图片和文件输入
- 支持多轮会话和独立工作区
- 支持 LiteLLM 兼容的大模型服务
- 支持内置工具和自定义 Python 工具
- 支持通过 MCP Server 扩展 Agent 工具
- 支持飞书消息桥接
- 支持飞书一次性和周期后台定时 Agent 任务
- 使用 `conf.toml` 统一管理应用配置和密钥
- YAML 格式存储会话历史，可读性更好
- 自动历史消息压缩（三级压缩策略），避免超出上下文限制
- 内置记忆系统，自动总结和保存关键信息
- 支持视频输入
- Token 上下文使用率与本轮输入、输出、总消耗统计，支持 `k` / `m` 单位，未返回的用量按 `0` 累计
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

Shell 沙盒按用户工作区复用：首次调用时创建，同一用户的不同会话共享沙盒中的 `/tmp`、网络和后台进程。`/tmp` 映射到 `cache/tmp/<user_id>`，同一用户的文件工具也可访问，沙盒销毁后文件保留。
同一用户的多个 shell 命令可在同一沙盒内并发执行，输出、超时和取消按请求独立处理。
每次命令使用独立 bash，并从工作区目录开始执行。正在运行或等待沙盒启动的请求会保持沙盒存活；最后一个请求结束后，
连续空闲达到 `tool.shell.sandbox_idle_timeout_seconds`（默认 600 秒，即 10 分钟）便自动销毁沙盒及其后台进程。
之后再次调用会创建新沙盒，工作区磁盘文件仍然保留。
Shell 和 stdio MCP 复用沙盒前会检查工作区、内置技能目录和 HOME 配置文件的设备号与 inode。挂载源被替换时会重建沙盒。
`build_sandbox_command` 返回启动参数 `args` 和复用指纹 `fingerprint`。对 `/tmp` 挂载，指纹只记录路径。

Docker 每 20 分钟按 `docker/cleanup_cache.py` 中的 `CLEANUP_RULES` 清理缓存。规则按顶层目录名匹配，保留期按文件修改时间计算。
清理任务默认同时处理两个独立目录，`MAX_CONCURRENCY` 控制并发上限。
规则目录内的普通文件和目录均按清理前的修改时间判断是否过期。过期文件直接删除，过期空目录从内到外删除，删除前复核设备号和 inode。
沙盒、后台工具结果和 MCP 的保留期为 24 小时。沙盒 `tmp` 和 `tmp/<user_id>` 两层目录始终保留。
飞书普通附件存放在 `feishu-attachments/<user_id>`。普通附件、文件夹归档和引用附件的保留期为 1 小时。
缓存根目录下的文件和未匹配规则的目录直接删除。

服务关闭时也会清理所有 shell 沙盒。沙盒异常退出或切换飞书令牌认证模式时会重新创建。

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
鉴权后的通道名（内部调用和定时任务为 `None`）以单个字符串显式传递到 Runner、技能加载和工具注册，供资源过滤表达式使用。
`ToolExecutor.execute` 和 `execute_one` 的 `channel` 默认均为 `None`。聊天工具调用显式传入通道，记忆整理直接调用 `execute`，使用默认值。

Skill 的 YAML frontmatter 和 MCP 配置都支持 `filter` 过滤表达式。配置了 `filter` 的资源仅在表达式
求值为真时展示或注册；省略 `filter` 的资源是公共资源，一律可见。过滤表达式作用于内置技能（含 `always` 技能）、
技能列表 API 中的内置技能，以及 MCP 状态、用途和工具注册。用户工作区技能由用户自行管理。
会话通过 `read_skill` 按名称加载当前可见技能，返回技能根目录及去掉 YAML frontmatter 的完整正文。
`always` 技能以同一格式注入提示词。参考文档使用 `read_file` 按路径读取。
技能内容按文件版本缓存，每次加载重新应用会话过滤条件。
技能列表和导入 API 将沙盒内路径序列化为 `path`，内部字段为 `sandbox_filepath`。
过滤控制资源加载，不是工作区文件的访问控制。同一 `user_id` 的工作区和历史仍然共享；需要系统间数据隔离时应使用独立的用户 ID。
MCP 在注册阶段过滤，不匹配时不会建立连接。同步聊天、定时任务和交互聊天使用相同的工具和技能注册规则。

表达式是 Python 布尔表达式的极小子集，可用 `and` / `or` / `not` 和括号组合下列函数。

- `channel("crm", ...)`：当前通道的名称（JWT `kid`）等于任一参数时为真，区分大小写精确匹配。
- `org("公司/研发/", ...)`：用户组织字符串以任一参数为前缀时为真，区分大小写按字面匹配，不解析通配符或自动补充分隔符。例如组织 `公司/研发/平台` 匹配 `org("公司/研发/")`，不匹配 `org("公司/销售/")`。
- `profile("finance", ...)` 区分大小写，精确匹配聊天表单或 `GET /skills` 查询参数传入的资源配置名称，例如 `-F 'profile=finance'` 或 `GET /skills?profile=finance`。省略该字段时，函数返回假。名称由调用方选择，需要限制通道或组织时，用 `and` 组合对应条件。

参数是非空字符串字面量，支持中文，不能有首尾空白；通道或组织未知（含查询失败）时对应函数为假。
表达式最长 1024 个字符。以下示例同时要求 CRM 通道、用户组织以 `公司/销售/` 开头，以及聊天表单传入 `profile=sales`。

```yaml
---
name: crm-report
description: CRM 报表助手
filter: channel("crm") and org("公司/销售/") and profile("sales")
---
```

```toml
[tool.mcp_servers.crm-api]
transport = "streamable-http"
url = "https://crm.example.com/mcp"
filter = 'channel("crm") and org("公司/销售/") and profile("sales")'
```

表达式经 `ast.parse` 解析后按严格节点白名单校验，再由服务端自行解释求值，不使用 `eval`/`exec`：
只允许 `and` / `or` / `not`、布尔常量和上述函数调用；属性访问、下标、lambda、推导式、f-string
等节点一律拒绝，无法执行任意代码或接触 Python 对象模型。旧的 `channel_tag`、`channel_tags`、
`organization_prefixes` 概念已移除：通道一律按名称（`kid`）匹配，资源条件统一写 `filter`。

`org()` 依赖 `[organization]` 配置的组织查询命令：

```toml
[organization]
command_template = "curl --fail --silent 'https://directory.example/organization?user_id=${user_id}'"
timeout = 10.0
```

查询命令在服务端执行，必须包含 `${user_id}` 或 `$user_id`，使用已鉴权的用户 ID，
不经过 shell；命令成功退出后的 UTF-8 stdout 去除首尾空白后作为组织字符串。
每次创建 Runner 时先查询一次，同一结果用于技能提示词和 MCP 注册；`GET /skills` 也先查询当前用户的组织。
组织不从 JWT 额外字段、渠道配置或会话元数据读取，也不跨用户或跨 Runner 缓存。
未配置查询命令、命令失败、超时（默认 10 秒）或输出为空时，用户组织视为未知，`org()` 不匹配任何前缀，
此时只有不依赖 `org()` 的过滤器和未配置 `filter` 的公共资源可见。

同步聊天和定时任务仍会加载 `ask-user-question` 技能。调用 `ask_user_question` 需要等待用户回答时，执行器立即返回工具错误。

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
- `feishu.output_mode` 可设为 `detailed`（默认，显示思考和工具详情）或 `brief`（将思考、回复摘要和工具进度汇总到一张折叠卡片，最终回复单独发卡）。

Docker 镜像会从 Gitee 仓库 `https://gitee.com/luojiaaoo/lark-cli` 的 `v1.0.101` 标签编译
`lark-cli` 和非阻塞的 `/usr/local/bin/lark-cli-auth`。独立的 `lark-token-manager` 服务负责设备授权、
令牌加密存储和周期刷新；`lark-cli` 通过内部接口取得当前 Xpeech 用户的短期令牌。
`app_id` 会编入 CLI，修改后需要重建 backend 镜像。授权用的 `app_secret` 由服务在运行时读取，
修改后重建相关容器即可。
backend 通过环境变量 `XPEECH_TOKEN_MANAGER_URL` 获取 lark-token-manager 的内部地址。

托管模式下，backend 为每条 Shell 命令注入 `SHELL_USER_JWT`。
`lark-cli` 和 `lark-cli-auth` 将它原样放入 Bearer 认证头，直接调用 lark-token-manager。
其全部 `/v1/*` 接口独立校验签名、有效期和 `aud=xpeech:shell-user`，仅从通过验签的 `sub`
提取用户 ID。调用方无需传 `user_id`，请求体、查询参数和 `x-user-id` 请求头中的身份信息均忽略。
缺少有效令牌返回 401。`/health` 仍可匿名访问。
沙盒就绪后，每条 Shell 命令执行前单独签发 JWT，有效期固定为 2 小时。
已启动的后台进程继续使用继承的令牌。
令牌过期后需在新命令中调用托管的飞书 CLI。已发起的设备授权由令牌服务继续处理，用户可以稍后确认。
聊天命令 `/feishu-auth` 按已认证用户签发同类型的短期令牌，
有效期由 `jwt.access_token_expire_seconds` 决定。升级时需一起重建 backend 和 lark-token-manager。

已有用户访问令牌时，通过环境变量 `LARKSUITE_CLI_USER_ACCESS_TOKEN` 注入即可，
用户身份命令会直接使用该令牌，跳过 lark-token-manager 的令牌获取、迁移和失效通知。
此时无需 `SHELL_USER_JWT`，令牌过期后由调用方替换：

```bash
LARKSUITE_CLI_USER_ACCESS_TOKEN="<lark_user_access_token>" lark-cli docs +fetch --doc "<文档 URL 或 token>" --as user
```

未提供令牌时使用下述托管认证流程。修改 CLI 后需重新构建 Docker 镜像才能生效。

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
│   ├── lark_token_manager/  # Lark 设备授权与令牌管理
│   └── mcp_token_manager/   # MCP OAuth2 授权与令牌管理
├── config/
├── provider/
└── utils/
```

依赖方向为 `subapp → 核心`；`agent`、`config`、`provider`、`utils` 等核心代码不导入
`subapp`。调度工具、共享协议和 HTTP 客户端统一位于 `agent/tools/schedule/`，
飞书任务管理、调度与结果投递位于 `subapp/channel/feishu/`，执行复用 `/chat_sync`。
所有服务统一使用 `uv run -m xpeech <服务名>` 启动。API 服务需要提供 MCP 令牌服务的内网地址。
Compose 已配置同样的启动参数。

## Docker Compose 部署

Compose 会启动以下容器：

- `lark-token-manager`：飞书用户令牌管理服务
- `mcp-token-manager`：单实例 MCP OAuth2 令牌管理服务，默认回调端口为 `7884`
- `backend`：Xpeech API、Agent 和工具执行服务，默认启动 8 个副本
- `nginx`：统一提供 Web、后端 API 和 MCP OAuth2 回调入口，按 JWT `sub` 将同一用户稳定分配到同一 backend
- `feishu`：单实例飞书长连接、任务管理和调度服务，通过 Docker 内网访问后端
- `web_client`：通过 Nginx 提供 Web 客户端和认证接口，默认访问地址为 `http://localhost:7939`

Nginx 使用普通 `hash $user_id` 直接选择 DNS 解析出的副本。这里不能使用
`consistent`：所有副本共用 `backend:8080` 名称时，它仍会在这些 IP 间轮询，
导致 `/chat` 和 `/answer_question` 落到不同进程，无法唤醒等待中的问答。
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
镜像内置 Noto CJK 中文字体（黑体、宋体，含常规和粗体）和 DejaVu 字体，
Shell 沙盒以只读方式共享 Fontconfig 配置与字体缓存。旧镜像需要重新构建并重建 backend：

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

后端默认暴露在 `http://localhost:7878`，Web 客户端默认暴露在
`http://localhost:7939`。可通过环境变量 `BACKEND_REPLICAS` 修改后端副本数，
通过 `BACKEND_PORT` 和 `WEB_CLIENT_PORT` 修改对外端口；lark-cli 使用设备授权流程，
不依赖这两个端口：

```bash
BACKEND_REPLICAS=8 BACKEND_PORT=8080 WEB_CLIENT_PORT=8081 docker compose up -d --build
```

Nginx 仅按 JWT `sub` 做普通哈希分流；没有 `sub` 时正常轮询，不使用 `x-user-id` 参与路由。
JWT 验签由 backend 负责。
`/chat`、`/answer_question`、文件和技能请求必须使用用户 JWT，且 `sub` 保持一致；对外接口忽略 `x-user-id` 请求头。
backend 直接访问飞书任务管理 API，用内部用户 JWT 的 `sub` 传递用户身份。升级时需一起更新 backend 和 feishu。
调整副本数或替换 backend 容器可能改变用户的映射，操作前应先等待
正在进行的 SSE 会话结束。

查看运行状态和日志：

```bash
docker compose ps
docker compose logs -f lark-token-manager mcp-token-manager backend nginx feishu web_client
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

切换协议时同步更新 `conf.toml` 中的对外地址。以下配置使用表中的域名和默认端口。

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

初始化只创建缺失的数据目录，已有内容不会覆盖。Python 函数 `build_memo_tree()` 扫描真实目录名和文件名，生成两层字符树放入本轮提醒。目录树直接来自文件系统，无需维护索引文件。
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

`/chat` 需要带用户 `sub` 的 Bearer JWT，并通过 `x-sender-name` 请求头传入发送者用户名。
用户 ID 只取已验签 JWT 的 `sub`；用户名包含非 ASCII 字符时，可以使用 UTF-8 URL 编码。

`user_id` 是用户的稳定标识（例如飞书工号），用于隔离工作区、技能和 MCP 连接；`session_id`
标识该用户的一次会话，用于隔离上下文、并发聊天和提问回答。同一个用户可以同时拥有多个会话。
所有通道均必须传入非空请求头 `x-session-id`，只接受规范的小写连字符 UUIDv7，
省略、空值或其他格式均返回 HTTP 422。
Web 客户端为新会话生成 UUIDv7，不提供默认会话；只有飞书桥接使用其 channel 内定义的固定
`DEFAULT_SESSION_ID`，并在聊天和答题请求中显式传入。
直接调用后端 `/chat_sync` 时，每次请生成新的 UUIDv7 作为 `x-session-id`。
同步执行从空历史开始，复用已有 ID 会覆盖同一通道、同一用户的对应会话历史。
Web 前端和飞书定时任务会在每次同步执行前自动生成新 ID。Web 代理原样转发调用方提供的 ID。
飞书通道的流式聊天和 `/chat_sync` 都提供定时任务工具
`feishu_schedule_cron`、`feishu_schedule_once`、`feishu_schedule_list` 和 `feishu_schedule_cancel`。
对外接口和飞书任务管理接口都从 JWT `sub` 读取用户身份。代码字段使用 `user_id`，Shell 通过 `SHELL_USER_JWT` 携带身份，
OAuth2 用户标识配置使用 `user_id_claim`。

会话历史按用户 ID 编码后的子目录隔离，保存在 `session_history_path` 目录中，文件名固定为
`channel=[channel]&session_id=[session_id].yaml`（各值使用 URL 编码）。普通会话和后台任务执行历史使用相同格式，
不保存执行类型。后台任务每次执行时生成 UUIDv7 格式的 `session_id`，保存历史时直接复用此 ID；
执行时间以文件修改时间为准。旧版包含 `type` 字段的历史文件不做兼容。
`llm.max_history_days` 控制历史文件的保留天数。加载历史时会清理超过保留天数未更新的文件，
并删除历史目录中不符合上述命名格式的文件。Web 客户端用于还原界面的原始事件历史另存于
`web_client.session_history_path`，由 `web_client.max_history_days` 独立控制，详见“Web 客户端”。
模型可感知当前 `session_id`，并通过 `list_sessions` 和 `read_session` 分页查看当前用户已保存的
普通会话及后台执行历史。历史查询只读，不会切换当前会话或自动合并其他会话的上下文。
系统提示词使用 XML 标签组织规则、指令、安全边界、身份、工作区说明、长期记忆和技能。
紧挨着放在每轮用户请求之前的 `<system-reminder>` 包含工作区 `memory/HISTORY.md` 去除末尾空白后的最后 4 行、
备忘录目录和适用的非交互模式说明。加载历史和整理记忆时过滤本轮提醒，压缩时保留当前轮的提醒。
连续三次调用同一个工具且参数相同时，整批工具结果之后会追加一条可随历史回放的会话提醒，等待工具除外。
发送模型请求和估算上下文时会移除提醒范围和用户时间戳等内部字段。

Xpeech 向模型网关发送 `X-Model-Affinity-Id` 请求头，值为从 `user_id` 和 `session_id` 派生的稳定 UUIDv5。
同一会话的多轮对话、工具调用后的续答、记忆整理和上下文压缩共用该值。不同用户即使使用相同的
飞书默认会话 ID，也会得到不同的值。
使用 New API 时，开启渠道亲和性，将 [示例规则](examples/new-api-channel-affinity.json) 追加到已有规则列表。
该规则优先读取 `X-Model-Affinity-Id`，缺失时依次尝试 ZCode 的 `X-Session-Id` 和请求体的
`prompt_cache_key`，按模型和分组优先复用渠道 1 小时。
如果上游按账号隔离缓存，建议每个账号单独建渠道，避免同一渠道内轮换不同账号的密钥。

同一会话同时只允许一个 `/chat` 请求，重复请求返回 HTTP 409；同一用户的不同会话可以并发运行，
并共享 workspace。文件读写和锁统一由 `xpeech/utils/file_io.py` 管理，同一路径的单次读写互斥，
覆盖写入通过同文件系统中的临时文件原子替换，读取会等待正在进行的受保护写入完成。
普通工作区文件在读取、处理和写回之间不持续持锁，并发编辑仍可能互相覆盖。
同名附件会在上传完成后原子分配名称，避免相互覆盖；
工作区模板只在文件不存在时创建。长期记忆整理按 `memory/MEMORY.md` 路径串行执行，
锁覆盖读取旧记忆、模型整理和保存新记忆，历史摘要追加也按文件串行执行。

上述锁适用于当前单进程 backend（`workers=1`）。Shell、MCP 和自定义工具直接操作文件时，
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
大模型信号量名额；没有活跃任务时返回 `{"stopped": false}`。停止也适用于等待模型名额或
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
- `/feishu-auth`：为当前用户申请适配 lark-cli `v1.0.101` 的 223 项预设用户权限和 `offline_access`。Web 和飞书私聊会以命令回复显示授权链接和可选的验证码。已有授权覆盖所需权限时，服务会复用可用令牌或刷新后重新核对。命令后的文字会被忽略。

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
Compose 自带 PostgreSQL 服务，数据持久化到项目的 `data/postgres` 目录，使用 `.env` 中的
`POSTGRES_DB`、`POSTGRES_USER`、`POSTGRES_PASSWORD` 初始化数据库。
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
| `POST /schedules` | 请求包含 `prompt`、`run_at`、`cron`、`sender_name`、`session_metadata`（必须包含 `open_id`）；两个时间字段都必填，未使用者传 `null`；返回 `{"task": {...}}` |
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

## 自定义工具

在 `conf.toml` 里指定工具包：

```toml
[llm]
tools_python_package = "custom_tools"
default_tools = ["echo", "hello"]
```

工具包示例：

```text
custom_tools/
  __init__.py
  test_tools.py
```

`custom_tools/__init__.py`：

```python
from .test_tools import echo, hello

__all__ = ["echo", "hello"]
```

`custom_tools/test_tools.py`：

```python
from typing import Annotated

from pydantic import BaseModel, Field

def hello():
    """Return a hello message."""
    return "hello"


class Message(BaseModel):
    content: Annotated[str, Field(description="The content to echo")]


def echo(message: Message):
    """Echo the message content."""
    return message.content

```

工具函数需要有 docstring。函数可以不接收参数，也可以接收一个 Pydantic `BaseModel` 参数。


## MCP 工具

可以在 `conf.toml` 的 `[tool.mcp_servers.<name>]` 下配置 MCP Server。启动会话时，Xpeech 会在后台并发连接并发现工具，首次对话无需等待 MCP 连接。同一用户的并发会话共享连接和发现任务。默认情况下，服务就绪后，其工具会自动出现在后续模型请求中。

启用 `defer_loading = true` 后，模型通过 `tool_search` 查询工具定义，通过 `tool_call` 传入完整注册名和参数对象。已知名称和参数时可以直接调用。工具定义随搜索结果返回。

搜索支持完整注册名、服务名、工具名、用途和参数名。只填服务名时按注册名排序。每次最多返回 `limit` 个完整定义，取值为 1 到 8 的整数，默认 8。更多匹配项在 `other_matches` 中列出。

`list_deferred_or_unready_mcp_servers` 读取本地状态，列出所有延迟加载服务和未就绪的普通服务。普通服务在 `ready`、`connected` 或 `idle` 时省略。空闲连接在调用时自动重连。`connecting` 表示正在发现工具，`unavailable` 表示上次连接或发现失败，`disconnected` 表示未连接。

连接失败后，下次对话会在后台重试。对于延迟服务，用途优先取服务端的初始化说明，其次取服务端描述和本地配置的 `description`。只有通过当前通道、组织和 profile 过滤条件的服务才会连接并出现在工具目录中。

每个服务都需要显式配置 `transport`，可选 `stdio`、`sse` 和 `streamable-http`。已有配置请将 `[tool.mcpServers.*]` 更新为 `[tool.mcp_servers.*]`。

stdio Server 示例

```toml
[tool.mcp_servers.filesystem]
transport = "stdio"
description = "读写工作区文件；任务需要本地文件操作时可等待此服务就绪"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
enabled_tools = ["*"]
execution_request_tools = ["write_*", "edit_*"]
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
远程 MCP 的用户隔离模式使用当前用户 workspace，共享模式使用 `<cache_path>/mcp/server__<sha256>` 作为 MCP workspace root，哈希基于原始服务名计算。stdio MCP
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
用户说“分享当前会话”后，先选择详细分享（含工具调用与结果）、对话分享（仅用户和助手回复）或摘要分享（仅归纳内容），
再通过 `create_browser_preview` 发布单个 HTML 文件。分享基于当前可见上下文；早期内容已被压缩时会注明缺失范围。

字段说明：

- `description`：可选的服务用途说明，默认空字符串。供模型在连接完成前判断当前任务是否需要等待此服务。
- `command` / `args`：启动 stdio MCP Server 的命令和参数。
- `url`：连接远程 MCP Server。`/sse` 结尾的地址使用 SSE transport，其他地址默认使用 streamable HTTP。
- `transport`：可选，显式指定 `stdio`、`sse` 或 `streamable-http`。省略时按 `command` 或 URL 自动判断。
- `env`：仅用于 stdio Server 的环境变量，例如 `env = { API_KEY = "your-key" }`；HTTP/SSE 不允许配置。禁止设置 `PATH` 和 `HOME`，两者统一由沙盒管理。
- `command_authorization_token_template`：连接远程 MCP Server 前执行的取 token 命令，stdout 作为 `authorization_token`。
- `oauth2`：远程 MCP 设备授权配置。令牌服务管理 `Authorization` 请求头，启用时按用户隔离连接。
- `user_scoped`：是否按用户隔离远程 MCP 连接，默认 `false`；stdio 始终按用户隔离，远程 MCP 配置 `command_authorization_token_template` 时也强制隔离。
- `headers`：远程 MCP Server 的请求头，支持按用户替换占位符。
- `verify_tls`：是否校验远程 HTTPS 证书，默认 `true`。仅在自签名证书且无法安装内部 CA 时设为 `false`。
- `enabled_tools`：允许注册的 MCP 原始工具名或通配模式，默认 `["*"]` 表示全部注册；`[]` 表示全部禁用。
- `defer_loading` 默认为 `false`。设为 `true` 时，模型用 `tool_search` 查询定义，用 `tool_call` 调用。
- `execution_request_tools`：需要用户确认的 MCP 原始工具名或通配模式，默认 `[]`；`["*"]` 表示所有已启用工具都需要确认。例如 `["write_*", "delete_*"]`。
- `filter`：资源过滤表达式，省略表示公共 MCP；表达式求值为真才连接并注册，语法和内置短名函数见上文「过滤表达式」。
- `tool_timeout`：单次 MCP 工具调用超时时间，单位秒。

`command` 和 `url` 只能二选一。`command_authorization_token_template` 仅适用于远程 MCP，每次
建立或重建用户连接时执行；命令中的 `$user_id` 和 `${user_id}` 会替换为当前用户 ID，
但命令不经过 shell。命令必须在 10 秒内成功退出，并在 stdout 输出非空 UTF-8 token。

`headers` 的值支持 `$user_id` / `${user_id}` 和 `$authorization_token` /
`${authorization_token}`。后两者由 `command_authorization_token_template` 的 stdout 提供。其他 MCP 配置不做
运行时字符串替换。仅使用用户 ID 请求头而不配置取 token 命令时，需设置 `user_scoped = true`。

stdio MCP 始终按 `(user_id, workspace)` 缓存和隔离；远程 MCP 配置 `oauth2`、`command_authorization_token_template` 或 `user_scoped = true` 时同样隔离，
各工作区独立续期和回收。其余远程 MCP 由不同用户共享配置相同的连接，使用 `<cache_path>/mcp/server__<sha256>` 作为 MCP roots。
需要访问用户工作区的远程 MCP 应设置 `user_scoped = true`。两种模式均在最后一次成功连接、工具发现或
MCP 工具调用后续期 20 分钟。空闲超时后自动关闭连接，正在连接、发现工具或执行调用时推迟回收。
空闲回收后，当前对话已注册的工具可在下一次调用时重新连接。显式关闭用户连接或关闭服务后，旧工具不能重新建立连接。失败的工具调用不会自动重放。

Xpeech 将服务名中的每个下划线替换为连字符，再去掉两端的连字符。例如 `_-crm_ops--` 显示为 `crm-ops`，`crm__hr` 显示为 `crm--hr`。
处理后的服务名必须由 1 至 32 个英文字母、数字或连字符组成。名称不合规或处理后重名时配置加载失败。
服务名预处理后，按 DeepSeek Harness（DSH）的规则生成 `mcp__<server>__<tool>`。完整名称只含英文字母、数字、下划线和连字符且不超过 64 个字符时原样保留。
解析时只按前两处 `__` 分割，工具名中的前导、末尾和连续下划线均保留。
如果含有非法字符或超过长度上限，将非法字符的每个 UTF-16 码元替换为一个下划线，最多保留前 51 个字符，再追加下划线和 12 位十六进制哈希。哈希由预处理后的服务名、空字节和原始工具名拼接后按 UTF-8 编码计算 SHA-256 得到。
例如 `automotive-intelligence-research` 正好 32 个字符，工具名在 25 个合法字符以内时可完整保留。调用 MCP 时仍使用原始工具名。
同一服务的多个已启用工具如果生成相同的注册名，该服务本次工具发现失败。
`enabled_tools` 和 `execution_request_tools` 均只匹配 MCP 原始工具名，支持 `*`、`?`、`[abc]`，区分大小写。

`execution_request_tools` 在 `enabled_tools` 筛选后生效，不会启用原本被禁用的工具。
命中的工具会增加必填的 `execution_description` 参数，说明字段不会传给 MCP 服务器。
需要确认时，交互模式通过 `question` 表单等待用户确认，非交互模式立即返回工具错误。

### 远程 MCP OAuth2 授权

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

回调已开放公网访问时，将 `token_manager_callback_public` 设为 `true`。当该开关为 `false` 且表格行提供授权码链接时，`/mcp-auth` 在「需要内网」列显示 `✓`，其他情况留空。未授权的服务排在前面，各组按 MCP 名称排序。描述取自 MCP 配置，最多 60 个字符。

从设备码配置升级时，请移除 MCP OAuth2 子表中配置的令牌端点、设备授权端点和客户端认证方式，由自动发现提供这些信息。API 启动参数 `--token_manager_url` 指定 backend 访问令牌服务的 HTTP(S) 源地址，Compose 已配置该参数。

授权及凭据以已鉴权用户 ID 和 MCP 服务名为键。使用现有静态 `Authorization` 配置可显式接入共享账号。

#### MCP OAuth 数据表

这次更新使用新的令牌表结构。已有旧版 MCP 令牌表的部署需要重建该表，用户随后通过 `/mcp-auth` 重新授权。

令牌服务启动时在 PostgreSQL 中创建 `mcp_oauth_tokens` 表，主键为 `(mcp_name, user_id)`。成功取得令牌后，保存资源地址、已授予权限、令牌、有效期和下次维护时间。时间字段使用 Unix 秒。客户端 ID 配置变更仅影响新授权。只有存在刷新令牌时，才会在 `refresh_client` JSON 列保存刷新所需的令牌端点、签发时的客户端 ID、认证方式及动态密钥。手动密钥从配置读取。访问令牌、刷新令牌和动态密钥均以明文保存，请限制数据库和备份的访问权限。刷新时原子更新令牌和刷新凭据。服务启动时清理已移除或关闭 OAuth2 的服务记录，令牌过期且无法刷新时删除对应记录。

待确认的授权链接、一次性 `state`、PKCE 验证值、设备码、轮询计划和追加权限请求保存在令牌服务内存中。重新获取链接失败时，原链接和设备码轮询在有效期内继续可用。重启后已签发的令牌仍可使用，未完成的授权需要重新发送 `/mcp-auth`。使用配置密钥时，颁发者和令牌端点仅在本次运行中绑定，重启后发起新授权时重新发现。

## 内置工具

Xpeech 提供丰富的内置工具，Agent 可以在对话中自动调用：

| 工具 | 说明 |
|------|------|
| `read_skill` | 按技能目录中的名称加载完整正文并返回技能根目录 |
| `read_file` | 读取工作区或内置技能目录中的文件内容，包括技能参考文档 |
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
| `ask_user_question` | 向用户发送表单提问 |
| `list_sessions` | 分页查看当前用户的普通会话和后台执行历史，包含各自的渠道名 |
| `read_session` | 按会话 ID 分页读取历史消息 |
| `feishu_schedule_cron` | 为当前飞书会话创建周期后台定时任务 |
| `feishu_schedule_once` | 为当前飞书会话创建单次后台定时任务 |
| `feishu_schedule_list` | 查看当前用户的定时任务 |
| `feishu_schedule_cancel` | 取消当前用户拥有的定时任务 |

`shell` 已接入本地 dcg 危险命令检查：普通命令直接执行，破坏性文件/Git 操作需要用户确认，系统高危命令直接拒绝；检查失败不执行，也不弹确认。
模型调用时必须填写
`execution_description`，说明本次具体要做什么及目的；界面会显示说明和实际执行参数，
执行确认复用 `question` 事件，使用 `type: "confirm"` 展示说明、参数和“确认” / “取消”按钮。
该类型不接受 `fields` 或表单提交配置，也不追加补充说明；按钮提交 `{"decision":"confirm"}` 或 `{"decision":"cancel"}`。
`ask_user_question` 仍固定使用 `type: "form"` 收集表单信息。
回传字符串包含 `confirm` 且不包含 `cancel` 时才会运行原工具；包含 `cancel`、不含 `confirm` 或等待超过 300 秒均不会执行。
等待确认不占用工具执行超时；非交互模式下，需要确认的调用会直接拒绝执行，不发起询问。

`xpeech/agent/tools/registry.py` 通过 `build_execution_request_tool(tool)` 注册同名包装函数，
需要确认时，每次调用都返回包含目标工具名、原始参数和执行函数的 `ExecutionRequest`。延迟加载的 MCP 工具通过 `tool_call` 转发该请求。
`loop.py` 检查 `execution.value` 后发出 `question` 事件，
用户确认后才调用保存的真实函数。非交互模式下，执行器在主循环发出表单前将确认和追问请求转换为工具错误。
Web 和飞书沿用现有 `/answer_question` 接口；后端直接检查整个回传字符串，不解析 JSON 或限定字段。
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

需要按本次调用决定是否询问时，可在注册代码中传入可选的 `requires_confirmation`：

```python
import json

from xpeech.agent.tools.execution_request import ExecutionDecision, build_execution_request_tool
from xpeech.agent.tools.shell import build_shell_tools


def requires_confirmation(payload: str) -> ExecutionDecision:
    request = json.loads(payload)
    # 仅 pwd 直接执行，其他命令均询问用户。
    return ExecutionDecision.ALLOW if request["command"] == "pwd" else ExecutionDecision.CONFIRM


provider.register_function_tool(
    build_execution_request_tool(
        build_shell_tools(workspace=workspace),
        requires_confirmation=requires_confirmation,
    )
)
```

回调接收 JSON 字符串，例如 `{"command":"pwd","execution_description":"查看当前目录"}`。
`execution_description` 与原工具参数位于同一层，仅包含调用时提供并通过参数模型校验的字段，
不补入未提供的默认参数。回调支持同步函数或 `async def`：返回 `ExecutionDecision.CONFIRM` 时询问用户，
返回 `ExecutionDecision.ALLOW` 时直接执行原工具；返回 `ExecutionDecision.DENY` 时直接拒绝，提示“发现高危命令，直接拒绝执行。”，
不发出 `question` 事件；省略回调时每次都询问。回调抛出异常、超时或返回其他类型时，
按工具错误返回，原工具不会执行。

回调必须返回枚举成员；旧的布尔值、`None` 和普通字符串均作为类型错误处理，不会执行工具。

Agent 运行时将 `not_interactive` 传给工具执行器。需要确认的调用立即返回错误，回调返回 `ExecutionDecision.ALLOW` 的调用可以直接执行。

直接执行时会移除 `execution_description`，仅把原工具参数传给原函数。
MCP 包装也支持此回调，需在 `registry.py` 的 `register_mcp_bindings` 注册参数中传入；
回调通过 Python 注册。省略回调时，匹配 `execution_request_tools` 的 MCP 工具每次调用都需要确认。

工具文本结果超过 `[tool].max_result_chars`（默认 10,000）时不会丢弃尾部内容：完整结果会以
文本文件保存到当前用户 workspace 的 `tool-results/`，工具消息返回原始内容前缀、总字符数和
相对文件路径。该阈值统一用于 shell、MCP、内置工具和自定义工具。`read_file` 是例外：执行器不会
把它的结果再次保存到 `tool-results/`；它会在返回内容超过该阈值时直接拒绝读取并提示缩小范围，
避免读取超长结果文件时再次生成结果文件。

`[tool].max_tool_timeout` 默认 300 秒，是每次工具调用的最终兜底上限。Shell、MCP 和网页抓取等
工具会先应用各自的执行或网络超时；触及兜底上限时，执行器取消该调用并把失败结果返回 Agent。
Shell 命令默认 120 秒超时，可在单次调用中通过 `timeout_ms` 指定，最大 240,000 毫秒；
超时后会终止命令及本次沙盒内的所有子进程，并把已产生的输出和超时状态返回 Agent。

### 工具安全

- **统一路径解析**：配置文件中的路径在加载时按 backend HOME 展开并转为绝对 `Path`；工作区文件 API/内置模型工具的路径参数保持字符串，在入口按当前工作区和沙盒 HOME 解析成绝对 `Path`，内部函数只接收 `Path`，不再兼容 `str | Path`。用户的 `~` 指向 `<workspace>/home`，`~用户名` 不会按 backend 账户展开；内部工作区 `Path` 通过 `resolve()` 规范化，不展开 backend HOME。MCP 参数按服务端协议透传，不根据字段名猜测本地路径。文件工具默认限制在工作区内，读取类操作可额外访问内置技能目录；Shell 文件系统访问由 bwrap 限制
- **预览目录隔离**：`create_browser_preview` 只能复制当前会话工作区内的目录或 HTML，每次写入 `<browser_preview_path>/<uuid>/`，请求子路径不能越出对应 UUID 目录
- **进程沙盒**：Shell 命令和 stdio MCP 通过 bubblewrap 运行，工作区可读写，内置技能目录只读挂载，系统运行时路径只读挂载，临时目录和工作区父目录使用 tmpfs 隔离；每个进程沙盒使用独立 PID 命名空间，仅保留 `CAP_DAC_OVERRIDE`，让 root 能访问挂载目录的内容；只读挂载仍禁止写入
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
- `/tmp` 按用户隔离，工作区父目录使用临时文件系统隔离，避免命令看到其他工作区。
- `/usr`、`/bin`、`/lib`、证书和 DNS 配置等系统路径以只读方式挂载，提供基础运行环境。
- `HOME` 会指向当前会话的 `<workspace>/home`；路径参数中的 `~` 也会解析到这个目录。
- `PATH` 会优先包含当前 HOME 下的 `.local/bin`、`.npm-global/bin` 和 `go/bin`，`uv tool install`、`npm install -g`、`go install` 的命令只在当前工作区持久化。
- `sandbox_home_path` 指定公共 HOME 配置源目录（默认为 `assets/sandbox-home`）；其中的所有文件都会保留相对路径，通过 bwrap 只读映射到每个 HOME。

`wrap_sandbox_command(..., network_isolation=True)` 默认开启网络隔离，通过 Python 标准库启动器协调 bwrap 和 slirp4netns；设为 `False` 时直接运行 bwrap，共享宿主机网络，同时保留文件系统、进程、IPC 和 HOME 隔离。Shell 使用默认值；stdio MCP 显式关闭网络隔离，可访问宿主机的 `localhost` 服务，仅依赖 `bwrap` 和 `bash`。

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
组织通过 `[organization].command_template` 按用户 ID 在服务端查询；配置了组织限制时，
查询未启用、失败、结果为空或不匹配都会拒绝访问。账号密码登录、OAuth2 登录和已有 Web
会话请求均执行校验，管理员也需匹配组织。该配置不限制使用业务 JWT 的嵌入模式。

channel 通过页面 URL 选择，账号密码、OAuth2 扫码和 OAuth2 链接登录都会将选择绑定到
服务端登录会话。登录成功后地址保留 `channel`，刷新页面按 URL 加载系统名和推荐问题；
授权码链接登录通过授权 `state` 找回服务端保存的 channel，回跳时恢复对应 URL 参数。
转发给后端的 JWT 使用该 channel 的 `kid` 和密钥，聊天、文件、问答与历史记录均跟随
会话 channel。已有其他 channel 的登录状态时，需要在目标登录页重新登录。
`channel` 与 `embed` 参数互斥；嵌入模式必须通过 `embed.js` 的 JS/JWT 认证流程接入，
不能通过登录页的 channel 参数建立嵌入认证，详见 [嵌入接入文档](xpeech/subapp/channel/web_client/README.md)。

Web 原始事件历史由 `web_client.session_history_path` 配置，默认为
`data/web_client/session_history`，按用户 ID 分目录、按 `channel + session_id` 命名 YAML 文件；
`web_client.max_history_days` 默认为 30，控制这类文件的保留天数。该目录与 Agent 的
`path.session_history_path` 模型消息历史相互独立。

### OAuth2 登录

Web 客户端支持多个 OAuth2 服务商。每个服务商选择授权码或设备授权（RFC 8628），登录页按
`provider_name` 显示登录选项。`display_type = "qrcode"` 显示二维码和下方的“打开授权链接”按钮，
`display_type = "link"` 显示授权按钮。页面显示剩余有效时间，过期后可手动刷新。
二维码过期时，页面会隐藏授权链接。

授权码登录默认使用链接、PKCE 和独立的随机 `state`，授权链接有效期为 5 分钟。
扫码后，原页面轮询登录状态。点击二维码下方的“打开授权链接”会在当前页发起新的授权码登录，
完成后由回调创建会话并跳转到首页。
设备授权默认显示二维码，按服务商返回的有效期和间隔轮询，无需回调地址。
点击设备授权链接会在新标签页打开授权页，原页面继续轮询并在授权成功后自动登录。
优先使用完整授权链接。服务商只提供普通验证地址时，用户需在授权页面输入显示的用户码。

当授权码服务商的 `display_type = "link"` 时，未登录用户可以通过
`/?oauth2provider=<服务商键>` 直接进入授权流程，跳过登录界面。参数与配置字典中的键精确匹配，
区分大小写。参数缺失或不匹配时仍显示普通登录页。以下链接对应 `[web_client.oauth2.feishu]`：

```text
https://assistant.example.com/?oauth2provider=feishu
```

页面会先创建一次性 OAuth2 授权链接，再将当前页面重定向到服务商授权页；创建失败时会显示
错误信息和重试按钮。指定设备授权服务商时，登录页会选中该服务商并等待用户确认授权。

### 登录提示词注入

`web_client.inject_prompt` 可以根据入口地址中的随机 `state`，调用任意命令取得下一条用户
消息的前缀，因此不依赖特定的 Redis、数据库或 HTTP 服务。账号密码、授权码和设备授权
三种登录方式均支持：

```toml
[web_client.inject_prompt]
enabled = true
command_template = "curl --fail --silent 'https://prompt.example.com/get?state=${state}'"
```

`command_template` 必须包含 `${state}` 或 `$state`，占位符可以出现在任意参数中，也可以重复
使用。服务端会将其替换为入口随机码，但不会启动 shell，而是把替换后的内容作为可执行文件
及参数运行。例如 `state = "fR7p2mN9kL4qT8vX"` 时，上述配置实际执行：

```text
curl --fail --silent https://prompt.example.com/get?state=fR7p2mN9kL4qT8vX
```

命令须在 10 秒内成功退出，并通过 stdout 输出 UTF-8 提示词；输出内容不限制长度。服务端不
解释输出格式，只去除首尾空白后将文本返回给 Web 客户端。`state` 长度为 16～128 个字符，
并须匹配 `^[A-Za-z0-9._~-]+$`；调用方应生成不可预测且只可消费一次的随机值。

使用账号密码登录或在登录页手动选择登录方式时，可以直接访问：

```text
https://assistant.example.com/?state=fR7p2mN9kL4qT8vX
```

需要直接进入指定 OAuth2 服务商时，同时传入 `oauth2provider`：

```text
https://assistant.example.com/?oauth2provider=feishu&state=fR7p2mN9kL4qT8vX
```

授权码链接登录回调会把原始入口 `state` 带回 Web 首页。账号密码、二维码和设备授权登录继续
使用当前地址中的 `state`。命令占位符始终使用原始入口 `state`。

三种方式都会在登录成功后通过受认证的 Web 接口执行命令，并将命令输出保存在当前标签页的
`sessionStorage` 中，同时从地址栏移除 `state`。发送前，输入框上方会显示提示词的前 100
个字符，并可展开查看全文。用户下一次发送消息时，实际请求内容会按以下格式拼接；消息气泡
仍只显示用户输入的原始消息。发送后该前缀立即从 `sessionStorage` 清除，提示栏随之消失，
且仅生效一次。

```text
<命令输出的提示词>

===

<用户消息>
```

### OAuth2 配置

```toml
[web_client.oauth2.feishu]
provider_name = "飞书"
client_id = "your-client-id"
client_secret = "your-client-secret"
token_url = "https://open.feishu.cn/open-apis/authen/v2/oauth/token"
userinfo_url = "https://open.feishu.cn/open-apis/authen/v1/user_info"
scopes = ["contact:user.base:readonly", "contact:user.employee:readonly"]
user_id_claim = ".data.employee_no"
username_claim = ".data.name"
auto_create_users = false
token_auth_method = "client_secret_post"

[web_client.oauth2.feishu.authorization_code]
authorization_url = "https://accounts.feishu.cn/open-apis/authen/v1/authorize"
redirect_uri = "https://assistant.example.com/api/auth/oauth2/callback"
use_pkce = true
```

使用设备授权时，将上面的 `authorization_code` 子表替换为以下配置。设备授权、令牌和
用户信息端点均须使用 HTTPS。公共设备客户端可设置 `token_auth_method = "none"` 并省略密钥。

```toml
[web_client.oauth2.feishu.device_code]
device_authorization_url = "https://accounts.feishu.cn/oauth/v1/device_authorization"
```

`user_id_claim` / `username_claim` 是对 userinfo JSON求值的
[jq](https://jqlang.github.io/jq/manual/) 查询，例如 `".data.employee_no"` 或
`".data.items[0].id"`。

可选的 `userinfo_filter` 提供二次访问校验：登录前对 userinfo JSON 求值该 jq
表达式，**有输出即放行，无输出则拒绝**，可作为认证之外的补充限制，例如只允许
某个部门的人登录：

```toml
userinfo_filter = 'select(.data.department == "R&D")'
```

注意应使用 `select()` 这类"条件不满足时无输出"的写法来表达拒绝条件；单纯的
布尔比较（如 `.data.department == "R&D"`）无论是否命中都会产生输出，起不到
限制作用。表达式在启动时校验合法性，配置无效会直接启动失败；求值过程中出现
运行时错误（如对 null 迭代）也会拒绝登录。

每个服务商使用一个独立的 `[web_client.oauth2.<服务商键>]` 表。迁移旧配置时，注释掉禁用的
服务商，移除 `enabled`，将 `authorization_url`、`redirect_uri`、`use_pkce` 和
`extra_authorization_params` 移入 `authorization_code` 子表。每个服务商只能配置一个授权子表。
`GET /api/config` 的 `oauth2` 字段按键返回已启用的服务商，`POST /api/auth/oauth2/qr`
通过 `provider_key` 选择服务商。
授权码服务商配置为 `qrcode` 时，点击“打开授权链接”会传入 `direct_login: true`。
扫码请求省略该字段，默认由原页面轮询完成登录。

使用授权码登录时，省略 `redirect_uri` 会按浏览器访问地址生成回调。请在 OAuth2 服务商后台登记完整的回调地址。服务端会用
`user_id_claim` 指定的用户信息字段查找本地用户的 `user_id`。默认
`auto_create_users = false`，管理员需要预先创建匹配的本地账号；设为 `true` 时会自动创建
普通用户，并使用 `username_claim` 作为显示名称。若服务商要求 HTTP Basic 方式提交客户端
密钥，可将 `token_auth_method` 改为 `client_secret_basic`。额外的授权参数可通过
`extra_authorization_params = { prompt = "login" }` 配置。

启动命令统一见[启动](#启动)章节。打开 `http://127.0.0.1:7939` 即可访问。
新数据库的初始管理员为 `admin` / `admin123456`；
