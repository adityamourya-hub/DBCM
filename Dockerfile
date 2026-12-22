# syntax=docker/dockerfile:1.7
# Multi-stage build: wheels are built in a throwaway stage; the runtime image contains
# only the installed package, runs as an unprivileged user and has no build toolchain.
ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels ".[service,postgres]"

FROM python:${PYTHON_VERSION}-slim AS runtime
ARG GIT_SHA=unknown
ARG VERSION=dev
LABEL org.opencontainers.image.title="dbcm-platform" \
      org.opencontainers.image.description="Physics-constrained generative design API and workers" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DBCM_GIT_SHA=${GIT_SHA} \
    # one BLAS thread per process: scale with replicas, not threads (override on HPC nodes)
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN groupadd --system --gid 10001 dbcm \
 && useradd --system --uid 10001 --gid dbcm --home-dir /app --shell /usr/sbin/nologin dbcm
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels "dbcm[service,postgres]" \
 && rm -rf /wheels
USER 10001:10001
EXPOSE 8000 9100
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"
ENTRYPOINT ["dbcm"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
