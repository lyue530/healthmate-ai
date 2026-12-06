# ---------------------------------------------------------------- build stage
FROM python:3.12-slim-bookworm AS build

# llama-cpp-python compiles llama.cpp from source, so the build stage needs a C++ toolchain.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

ENV UV_FROZEN=1 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /code

# Dependencies first so code edits do not trigger a rebuild of llama.cpp.
COPY pyproject.toml uv.lock README.md /code/
# Keep host-specific CPU flags out of the image. Use a portable AVX2 baseline
# on x86 and let llama.cpp use its generic baseline on ARM.
ARG TARGETARCH
RUN export CMAKE_ARGS="-DGGML_NATIVE=OFF"; \
    if [ "$TARGETARCH" = "amd64" ]; then \
      export CMAKE_ARGS="$CMAKE_ARGS -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"; \
    fi; \
    uv sync --frozen --no-dev --no-install-project

# Bake the local LLM into the image so the container never needs network access.
COPY scripts/download_model.py /code/scripts/download_model.py
RUN /code/.venv/bin/python scripts/download_model.py

COPY healthmate /code/healthmate
RUN uv sync --frozen --no-dev

# Build the fitted forecasting models using the processed features tracked in Git.
COPY data/processed /code/data/processed
COPY scripts/train.py /code/scripts/train.py
RUN OMP_NUM_THREADS=2 /code/.venv/bin/python scripts/train.py

# ---------------------------------------------------------------- runtime stage
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /code
COPY --from=build /code /code
# The build stage supplies the processed tables and fitted models for /forecast.
COPY eval/results /code/eval/results

ENV PATH="/code/.venv/bin:$PATH" HEALTHMATE_ROOT=/code
EXPOSE 80
CMD ["fastapi", "run", "healthmate/api.py", "--port", "80"]
