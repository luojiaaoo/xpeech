---
name: lark-cli-user-token
description: 为需要直接调用飞书 OpenAPI 的自定义脚本取得当前用户的 user_access_token，并在同一次 Shell 调用中将令牌用于 API 请求。
---

# 飞书用户访问令牌

自定义脚本需要使用当前用户身份调用飞书 OpenAPI 时，运行 `/usr/local/bin/lark-cli-user-token`。命令使用当前 Shell 的用户身份向 lark-token-manager 获取令牌。成功时 stdout 只输出一行令牌，失败时退出码非零并将提示写入 stderr。

在同一次 Shell 调用中捕获令牌，并通过 `Authorization: Bearer` 请求头传给飞书 OpenAPI。只返回业务接口的结果，避免令牌进入聊天、工具输出、日志或文件。以下示例查询当前飞书用户的信息。

```bash
set +x
token="$(/usr/local/bin/lark-cli-user-token)" || exit $?
printf 'Authorization: Bearer %s\n' "$token" | curl --disable --fail --silent --show-error \
  --header @- https://open.feishu.cn/open-apis/authen/v1/user_info
```

若 stderr 返回 `authorization_required`，将其中的完整 URL 作为 `[打开飞书授权页面](完整 URL)` 交给用户，授权后再重跑脚本。若业务接口提示缺少 scope，读取 `lark-cli-auth` 技能，按本次操作所需权限发起授权。
