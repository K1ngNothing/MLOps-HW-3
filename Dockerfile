FROM ghcr.io/astral-sh/uv:0.12.18 AS uv
FROM python:3.12.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
COPY src ./src
COPY data ./data
COPY config.toml ./
RUN useradd --uid 10001 --create-home app
USER app
CMD ["uvicorn", "src.agent:app", "--host", "0.0.0.0", "--port", "8000"]
