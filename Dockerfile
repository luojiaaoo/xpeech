ARG GO_VERSION=1.27.3
FROM docker.1ms.run/library/golang:${GO_VERSION}-bookworm AS lark-cli-builder

ENV GOPROXY=https://goproxy.cn,direct \
    UV_PYTHON=3.12 \
    UV_HTTP_TIMEOUT=200 \
    UV_PYTHON_INSTALL_MIRROR=https://registry.npmmirror.com/-/binary/python-build-standalone/ \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_INSTALL_DIR=/usr/local/bin \
    UV_NO_MODIFY_PATH=1

RUN curl -fsSL https://gitee.com/luojiaaoo/uv/releases/download/0.12.5/uv-installer.sh | sh && \
    uv --version && \
    uv python install

WORKDIR /src/lark-cli

ARG LARK_CLI_VERSION=v1.0.101
RUN git init -q && \
    git fetch --depth=1 https://gitee.com/luojiaaoo/lark-cli.git "refs/tags/${LARK_CLI_VERSION}:refs/tags/${LARK_CLI_VERSION}" && \
    git checkout --detach "refs/tags/${LARK_CLI_VERSION}"
COPY feishu.lark-cli/main.go ./main.go
COPY feishu.lark-cli/generate.py /build/generate.py
COPY feishu.lark-cli/mycred/mycred.go.tmpl /build/mycred.go.tmpl
COPY feishu.lark-cli/oauth/main.go.tmpl /build/oauth-main.go.tmpl
COPY feishu.lark-cli/oauth/main_test.go ./cmd/xpeech-lark-cli-auth/main_test.go
COPY feishu.lark-cli/user-token/ ./cmd/xpeech-lark-cli-user-token/
RUN --mount=type=bind,source=conf.toml,target=/build/conf.toml,readonly \
    uv run --no-project python /build/generate.py \
        --config /build/conf.toml \
        --template /build/mycred.go.tmpl \
        --output ./mycred/mycred.go && \
    uv run --no-project python /build/generate.py \
        --config /build/conf.toml \
        --template /build/oauth-main.go.tmpl \
        --output ./cmd/xpeech-lark-cli-auth/main.go
RUN --mount=type=cache,target=/go/pkg/mod \
    --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 go test ./cmd/xpeech-lark-cli-auth ./cmd/xpeech-lark-cli-user-token && \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w -X github.com/larksuite/cli/internal/build.Version=${LARK_CLI_VERSION#v}" -o /out/lark-cli . && \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/lark-cli-auth ./cmd/xpeech-lark-cli-auth && \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/lark-cli-user-token ./cmd/xpeech-lark-cli-user-token

FROM m.daocloud.io/docker.io/library/ubuntu:24.04

COPY --from=lark-cli-builder /usr/local/go /usr/local/go

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
    UV_PYTHON=3.12 \
    UV_HTTP_TIMEOUT=200 \
    UV_PYTHON_INSTALL_MIRROR=https://registry.npmmirror.com/-/binary/python-build-standalone/ \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_INSTALL_DIR=/usr/local/bin \
    UV_NO_MODIFY_PATH=1 \
    PATH=/usr/local/go/bin:${PATH}

RUN go version

ARG DEBIAN_FRONTEND=noninteractive

# 软件源与 CA 证书：供后续 apt、curl、Git 等工具校验 HTTPS 证书。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    sed -i \
        -e 's|http://archive.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' \
        -e 's|http://security.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' \
        -e 's|http://ports.ubuntu.com/ubuntu-ports|https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports|g' \
        /etc/apt/sources.list.d/ubuntu.sources && \
    apt-get -o Acquire::https::Verify-Peer=false update && \
    apt-get -o Acquire::https::Verify-Peer=false install -y --no-install-recommends ca-certificates

# 各组独立成层。apt 索引由 BuildKit 缓存，每组执行时刷新。
# 补充文件检索、格式识别和文本处理工具。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        ripgrep fd-find tree file less moreutils dos2unix

# 数据处理：JSON、CSV/TSV、XML 和 SQLite，优先通过命令行组合处理。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        jq miller xmlstarlet sqlite3

# 下载、仓库、归档、定时清理和时区支持。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        cron curl git zip unzip bzip2 xz-utils p7zip-full tzdata

# Shell 沙盒：bubblewrap 隔离进程和文件系统，slirp4netns 提供出站网络。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        bubblewrap slirp4netns

# C/C++ 开发：编译、构建、依赖探测、静态检查、调试与代码格式化。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config cppcheck gdb clang-format

# 音视频处理：转码、提取音轨及媒体文件分析。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends ffmpeg

# 图形与 CAD 运行库：为依赖 OpenGL/GLU 的图形处理工具提供动态库。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends libgl1 libglu1-mesa

# 网络报文分析：解析 PCAP/PCAPNG，导出协议字段和 JSON。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends tshark

# Office 文档：无界面处理和转换文字文档、演示文稿、表格及绘图文件。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        libreoffice-writer libreoffice-impress libreoffice-calc libreoffice-draw \
        libreoffice-java-common openjdk-11-jre-headless

# 邮件附件：从本地 MIME 邮件文件提取附件。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends ripmime

# PDF 与文档转换：检索、渲染、OCR 和格式转换。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        poppler-utils qpdf pdfgrep img2pdf ocrmypdf pandoc weasyprint wkhtmltopdf

# LaTeX：XeLaTeX、中文支持和 Pandoc 默认模板所需的字体。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        texlive-xetex texlive-lang-chinese texlive-fonts-recommended lmodern

# 图片处理：裁剪、拼接、HEIC 转换、SVG 渲染及 EXIF 元数据。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        imagemagick libimage-exiftool-perl libheif-examples librsvg2-bin

# OCR：识别图片和扫描件中的英文、简体中文文字。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-chi-sim

# 系统字体：常用中西文字体、楷体和 Emoji，统一通过 apt 安装。
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        fontconfig fonts-dejavu-core fonts-noto-cjk fonts-wqy-microhei \
        fonts-arphic-ukai fonts-liberation fonts-noto-color-emoji

RUN fc-cache -f && \
    test -n "$(fc-list :lang=zh file)" && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# 安装 DCG，用于 shell 的破坏性命令保护。
ARG DCG_VERSION=0.16.0
RUN DCG_ARCH="$(uname -m)" && \
    case "$DCG_ARCH" in \
        x86_64) DCG_TARGET="x86_64-unknown-linux-musl" ;; \
        aarch64) DCG_TARGET="aarch64-unknown-linux-gnu" ;; \
        *) echo "Unsupported dcg architecture: $DCG_ARCH" >&2; exit 1 ;; \
    esac && \
    DCG_ASSET="dcg-${DCG_TARGET}.tar.xz" && \
    DCG_RELEASE_URL="https://gitee.com/luojiaaoo/destructive_command_guard/releases/download/v${DCG_VERSION}" && \
    DCG_TMP_DIR="$(mktemp -d)" && \
    curl -fsSL --retry 3 "${DCG_RELEASE_URL}/${DCG_ASSET}" -o "${DCG_TMP_DIR}/${DCG_ASSET}" && \
    curl -fsSL --retry 3 "${DCG_RELEASE_URL}/${DCG_ASSET}.sha256" -o "${DCG_TMP_DIR}/${DCG_ASSET}.sha256" && \
    (cd "$DCG_TMP_DIR" && sha256sum -c "${DCG_ASSET}.sha256") && \
    tar -xJf "${DCG_TMP_DIR}/${DCG_ASSET}" -C "$DCG_TMP_DIR" && \
    install -m 0755 "${DCG_TMP_DIR}/dcg" /usr/local/bin/dcg && \
    rm -rf "$DCG_TMP_DIR" && \
    dcg --version

# 安装 mdBook
RUN MDBOOK_VERSION=0.5.4 && \
    MDBOOK_ARCH="$(uname -m)" && \
    case "$MDBOOK_ARCH" in \
        x86_64) MDBOOK_SHA256="5222beabd3e37dc5be0d18ff99b79058469354db5c220153a1b92db5ba12be89" ;; \
        aarch64) MDBOOK_SHA256="753e5c5c363ee8a56972344dcf91466f005a51db84a7aeffe427ae3ef83d6d44" ;; \
        *) echo "Unsupported mdBook architecture: $MDBOOK_ARCH" >&2; exit 1 ;; \
    esac && \
    MDBOOK_ASSET="mdbook-v${MDBOOK_VERSION}-${MDBOOK_ARCH}-unknown-linux-musl.tar.gz" && \
    MDBOOK_TMP_DIR="$(mktemp -d)" && \
    curl -fsSL --retry 3 --connect-timeout 10 --max-time 60 \
        "https://gitee.com/luojiaaoo/mdBook/releases/download/v${MDBOOK_VERSION}/${MDBOOK_ASSET}" \
        -o "$MDBOOK_TMP_DIR/$MDBOOK_ASSET" && \
    printf '%s  %s\n' "$MDBOOK_SHA256" "$MDBOOK_TMP_DIR/$MDBOOK_ASSET" | sha256sum -c - && \
    tar -xzf "$MDBOOK_TMP_DIR/$MDBOOK_ASSET" -C "$MDBOOK_TMP_DIR" mdbook && \
    install -m 0755 "$MDBOOK_TMP_DIR/mdbook" /usr/local/bin/mdbook && \
    rm -rf "$MDBOOK_TMP_DIR" && \
    mdbook --version

# 安装 Lightpanda，供 stdio MCP 使用。
RUN LIGHTPANDA_VERSION=1.0.10 && \
    LIGHTPANDA_ARCH="$(uname -m)" && \
    case "$LIGHTPANDA_ARCH" in \
        x86_64) LIGHTPANDA_SHA256="72b2d02b9deddbd168e9aef5ee57636fd016585413d26f6d5846d48944343e82" ;; \
        aarch64) LIGHTPANDA_SHA256="3e48324f29e8894e37794f32d6169b8f5a69bbbeda4744389f8511f0ce6c1260" ;; \
        *) echo "Unsupported Lightpanda architecture: $LIGHTPANDA_ARCH" >&2; exit 1 ;; \
    esac && \
    LIGHTPANDA_TMP="$(mktemp)" && \
    curl -fsSL --retry 3 --connect-timeout 10 --max-time 300 \
        "https://gitee.com/luojiaaoo/browser/releases/download/${LIGHTPANDA_VERSION}/lightpanda-${LIGHTPANDA_ARCH}-linux" \
        -o "$LIGHTPANDA_TMP" && \
    printf '%s  %s\n' "$LIGHTPANDA_SHA256" "$LIGHTPANDA_TMP" | sha256sum -c - && \
    install -m 0755 "$LIGHTPANDA_TMP" /usr/local/bin/lightpanda && \
    rm -f "$LIGHTPANDA_TMP" && \
    lightpanda version

RUN ARCH=$(uname -m) && \
    if [ "$ARCH" = "aarch64" ]; then NODE_ARCH="arm64"; else NODE_ARCH="x64"; fi && \
    curl -fsSL "https://registry.npmmirror.com/-/binary/node/v24.4.1/node-v24.4.1-linux-${NODE_ARCH}.tar.gz" | tar -xz -C /usr/local --strip-components=1 && \
    node --version && \
    npm --version

RUN curl -fsSL https://gitee.com/luojiaaoo/uv/releases/download/0.12.5/uv-installer.sh | sh && \
    uv --version && \
    uv python install

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY xpeech/ ./xpeech/
COPY assets/ ./assets/
RUN uv sync --frozen --no-dev

RUN npm config set registry https://registry.npmmirror.com/

RUN cd xpeech/subapp/channel/web_client/frontend && \
    npm install --no-audit --no-fund && \
    npm run build && \
    rm -rf node_modules

COPY --from=lark-cli-builder /out/lark-cli /usr/local/bin/lark-cli
COPY --from=lark-cli-builder /out/lark-cli-auth /usr/local/bin/lark-cli-auth
COPY --from=lark-cli-builder /out/lark-cli-user-token /usr/local/bin/lark-cli-user-token

COPY docker/cleanup_cache.py ./docker/cleanup_cache.py
RUN printf '%s\n' '0 0 * * * cd /app && /app/.venv/bin/python docker/cleanup_cache.py > /dev/null 2>&1' | crontab -

ENTRYPOINT ["/bin/sh", "-c", "/etc/init.d/cron start && exec uv run -m xpeech \"$@\"", "--"]
