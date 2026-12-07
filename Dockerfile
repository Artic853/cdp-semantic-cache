# Runtime image for the online router. The local embedding model is NOT baked
# in: production uses the Bedrock backend, so the image stays slim and does not
# ship torch. The 'local' extra is for laptop/benchmark use only.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY pyproject.toml README.md ./
COPY cdp ./cdp
COPY scripts ./scripts
RUN pip install --upgrade pip && pip install ".[bedrock,stores,server]"

RUN useradd --create-home --uid 10001 router
USER router
EXPOSE 8080
# create_app() builds the platform from environment configuration.
CMD ["uvicorn", "cdp.server.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
