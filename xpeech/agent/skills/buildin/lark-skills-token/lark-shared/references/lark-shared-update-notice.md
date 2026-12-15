# 版本与 `_notice`

运行 `lark-cli --version` 查看 Xpeech 镜像内的 CLI 版本。CLI 和 Xpeech 内置技能随 backend 镜像发布，由部署者升级 Xpeech 并重建镜像。

Xpeech 的 CLI 关闭版本和技能更新通知。若命令返回 `_notice.deprecated_command`，后续调用使用其中的 `replacement`。先完成当前任务，用户询问版本或 notice 时再说明相关信息。
