# syntax=docker/dockerfile:1
FROM postgres:17-alpine

ADD --checksum=sha256:dc080c511a6354a1628eb19f9bc8e77ce880dde16c889744a6814c8c0006e36c \
    https://codeload.github.com/pgvector/pgvector/tar.gz/refs/tags/v0.8.3 /tmp/pgvector.tar.gz
RUN set -eux; \
    apk add --no-cache --virtual .pgvector-build build-base; \
    mkdir /tmp/pgvector; \
    tar -xzf /tmp/pgvector.tar.gz --strip-components=1 -C /tmp/pgvector; \
    make -C /tmp/pgvector -j "$(nproc)" OPTFLAGS= with_llvm=no; \
    make -C /tmp/pgvector install OPTFLAGS= with_llvm=no; \
    rm -rf /tmp/pgvector /tmp/pgvector.tar.gz; \
    apk del .pgvector-build
