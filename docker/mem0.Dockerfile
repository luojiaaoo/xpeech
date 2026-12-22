FROM ghcr.io/astral-sh/uv:0.11.27 AS uv
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH=/app/.venv/bin:$PATH
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --group mem0 --no-install-project
COPY xpeech/ ./xpeech/

CMD ["python", "-m", "xpeech", "mem0", "--port", "8092"]
