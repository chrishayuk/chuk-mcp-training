# chuk-train-mcp — the hosted MCP surface (HTTP, per-caller bearer passthrough).
# Build context is the repo root:
#   fly deploy -c deploy/mcp/fly.toml --dockerfile deploy/mcp/Dockerfile

FROM python:3.12-slim AS build
RUN pip install --no-cache-dir uv
COPY mcp/ /build/
WORKDIR /build
# Install exactly the dependency set CI tested: the lockfile, not a fresh
# resolve. `uv pip install .` re-resolves at build time, so a chuk-mcp-server /
# httpx / pydantic release could land in production having never run against
# this package's tests -- the deploy is gated on those tests, which only means
# something if prod and CI install the same graph. Runtime deps only (--no-dev),
# then the project itself without re-resolving.
RUN uv export --frozen --no-dev --no-emit-project --format requirements-txt \
        > /tmp/requirements.txt \
    && uv pip install --system --no-cache -r /tmp/requirements.txt \
    && uv pip install --system --no-cache --no-deps .

FROM python:3.12-slim
RUN useradd --create-home mcp
COPY --from=build /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=build /usr/local/bin/chuk-train-mcp /usr/local/bin/chuk-train-mcp
USER mcp
EXPOSE 8710
# Zero credentials on purpose: every MCP caller's own bearer is forwarded to
# the control plane, which enforces RBAC per caller. Only the CP URL is set
# (fly.toml [env]).
CMD ["chuk-train-mcp", "--http", "--host", "0.0.0.0", "--port", "8710"]
