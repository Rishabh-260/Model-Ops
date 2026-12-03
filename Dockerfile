FROM ghcr.io/astral-sh/uv:0.11.15 AS uv
FROM python:3.12-slim-bookworm

ENV PATH="/opt/venv/bin:$PATH" \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

COPY --from=uv /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r modelops && useradd -r -m -g modelops modelops \
    && mkdir -p /mlartifacts /home/modelops/.prefect \
    && chown modelops:modelops /mlartifacts /home/modelops/.prefect

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev
COPY model_ops/ model_ops/
COPY data/ data/

USER modelops
EXPOSE 8000
CMD ["uvicorn", "model_ops.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
