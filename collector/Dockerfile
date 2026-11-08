FROM python:3.14-slim 
# Setup uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
RUN uv --version
RUN apt-get update

# Setup `deno` for yt-dlp
RUN apt-get install -y --no-install-recommends curl unzip ca-certificates
ENV DENO_INSTALL=/usr/local
RUN curl -fsSL https://deno.land/install.sh | sh
RUN deno --version

# Install torch dependencies
RUN apt-get install -y --no-install-recommends libgomp1

# Build application
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy 

ARG GPU=amd

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group "$GPU" --no-install-project

COPY README.md config.toml sets.toml cookiefile ./
COPY src ./src
COPY web ./web
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group "$GPU"

# Expose application to the world
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "collector"]
