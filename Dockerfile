FROM python:3.12-slim AS build

WORKDIR /build
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN python -m pip install --no-cache-dir build \
    && python -m build --wheel --sdist

FROM python:3.12-slim

ENV EINHERI_HOST=127.0.0.1 \
    EINHERI_PORT=8090 \
    XDG_CONFIG_HOME=/config \
    XDG_DATA_HOME=/data \
    XDG_CACHE_HOME=/cache

RUN useradd --create-home --uid 10001 einheri
COPY --from=build /build/dist/*.whl /tmp/
RUN python -m pip install --no-cache-dir /tmp/*.whl \
    && rm -f /tmp/*.whl
USER einheri
VOLUME ["/data", "/config", "/cache"]
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=3).read()"
CMD ["ein", "serve", "--host", "127.0.0.1", "--port", "8090"]
