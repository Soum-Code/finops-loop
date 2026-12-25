FROM python:3.13-slim
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY finops_loop ./finops_loop
ENV PATH="/app/.venv/bin:$PATH" HF_HUB_OFFLINE=1
USER nobody
EXPOSE 8100
CMD ["uvicorn", "finops_loop.api:build", "--factory", "--host", "0.0.0.0", "--port", "8100"]
