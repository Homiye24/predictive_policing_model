FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY configs ./configs
COPY src ./src
COPY data ./data

RUN uv sync --locked --no-dev --extra visualization

ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "uv run --no-sync predictive-policing dashboard --host 0.0.0.0 --port ${PORT:-8080}"]
