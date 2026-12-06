# safrOn1.0 — On-Device SLM Assistant
#
# This container runs the FastAPI app + chat UI. Models are NOT baked into
# the image (they're multi-GB GGUF files) — mount them at runtime via the
# volumes in docker-compose.yml, or `docker run -v`.
#
# llama-cpp-python compiles a native extension at install time, so the
# build stage needs a C/C++ toolchain and cmake even though the final
# runtime image doesn't.

FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .

# Build wheels here so the final image doesn't need the full toolchain.
ARG LLAMA_BUILD_JOBS=2
ENV CMAKE_BUILD_PARALLEL_LEVEL=${LLAMA_BUILD_JOBS} CMAKE_ARGS=-DGGML_NATIVE=OFF
RUN --mount=type=cache,target=/root/.cache/pip \
    pip wheel --wheel-dir /wheels -r requirements.txt


FROM python:3.11-slim AS runtime

# libgomp1 is a runtime dependency of llama.cpp's compiled extension
# (OpenMP threading) — needed even though the build toolchain isn't.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

COPY app/ ./app/
COPY LICENSE ./LICENSE
COPY models/README.md ./models/README.md

# Not baked in: mount a real models/ and data/ directory at runtime (see
# docker-compose.yml) so models and ingested documents persist and don't
# require rebuilding the image.
RUN mkdir -p /app/models /app/data /app/app/storage

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; from app.core.config import settings; urllib.request.urlopen(f'http://localhost:{settings.PORT}/health', timeout=3)" || exit 1

CMD ["python", "-m", "app.main"]
