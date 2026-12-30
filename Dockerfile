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
    CGO_ENABLED=0 go test ./cmd/xpeech-lark-cli-auth && \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w -X github.com/larksuite/cli/internal/build.Version=${LARK_CLI_VERSION#v}" -o /out/lark-cli . && \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/lark-cli-auth ./cmd/xpeech-lark-cli-auth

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

RUN sed -i \
        -e 's|http://archive.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' \
        -e 's|http://security.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' \
        -e 's|http://ports.ubuntu.com/ubuntu-ports|https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports|g' \
        /etc/apt/sources.list.d/ubuntu.sources && \
    apt-get -o Acquire::https::Verify-Peer=false update && \
    apt-get -o Acquire::https::Verify-Peer=false install -y --no-install-recommends ca-certificates && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        bubblewrap slirp4netns cron curl ffmpeg git jq zip tzdata xz-utils \
        build-essential cppcheck tshark libgl1 libglu1-mesa \
        cmake ninja-build pkg-config gdb clang-format \
        libreoffice-writer libreoffice-impress libreoffice-calc libreoffice-draw \
        libreoffice-java-common openjdk-11-jre-headless \
        poppler-utils pandoc tesseract-ocr tesseract-ocr-eng tesseract-ocr-chi-sim \
        fontconfig fonts-dejavu-core fonts-noto-cjk && \
    fc-cache -f && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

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
COPY custom_tools/ ./custom_tools/
COPY assets/ ./assets/
RUN uv sync --frozen --no-dev

RUN npm config set registry https://registry.npmmirror.com/

RUN cd xpeech/subapp/channel/web_client/frontend && \
    npm install --no-audit --no-fund && \
    npm run build && \
    rm -rf node_modules

COPY --from=lark-cli-builder /out/lark-cli /usr/local/bin/lark-cli
COPY --from=lark-cli-builder /out/lark-cli-auth /usr/local/bin/lark-cli-auth

COPY docker/cleanup_cache.py ./docker/cleanup_cache.py
RUN printf '%s\n' '*/20 * * * * cd /app && /app/.venv/bin/python docker/cleanup_cache.py > /dev/null 2>&1' | crontab -

ENTRYPOINT ["/bin/sh", "-c", "/etc/init.d/cron start && exec uv run -m xpeech \"$@\"", "--"]
