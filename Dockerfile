# ============================================================
#  Quant AI Agent — Dockerfile
#  Phase 8: 최종 통합
#  Base: Python 3.11-slim (Debian Bookworm)
#  Multi-stage build: builder → production / development
# ============================================================

ARG PYTHON_VERSION=3.11
ARG BUILD_DATE=unknown
ARG GIT_COMMIT=unknown

# ────────────────────────────────────────────
# Stage 1: base
#   공통 OS 패키지 + 비루트 사용자 설정
# ────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim-bookworm AS base

# 레이블 (OCI 표준)
LABEL org.opencontainers.image.title="Quant AI Agent" \
      org.opencontainers.image.description="Claude 기반 알고리즘 트레이딩 시스템 — Phase 8" \
      org.opencontainers.image.version="8.0.0" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      maintainer="quant-agent"

# 환경 변수 (Python)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    TZ=America/New_York

# 타임존 설정
RUN ln -snf /usr/share/zoneinfo/${TZ} /etc/localtime \
    && echo ${TZ} > /etc/timezone

# 시스템 패키지 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    # 빌드 도구
    build-essential \
    gcc \
    g++ \
    gfortran \
    # 과학 계산 라이브러리
    libopenblas-dev \
    liblapack-dev \
    libffi-dev \
    libssl-dev \
    # DB 클라이언트
    libpq-dev \
    postgresql-client \
    # 유틸리티
    curl \
    wget \
    git \
    ca-certificates \
    tzdata \
    # 런타임 의존성
    libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 비루트 사용자 생성 (보안)
RUN groupadd --gid 1000 quant \
    && useradd --uid 1000 --gid quant --shell /bin/bash --create-home quant

# 작업 디렉터리
WORKDIR /app

# ────────────────────────────────────────────
# Stage 2: builder
#   Python 의존성 빌드 (휠 캐시)
# ────────────────────────────────────────────
FROM base AS builder

# pip / wheel / setuptools 최신화
RUN pip install --upgrade pip wheel setuptools

# requirements 먼저 복사 (캐시 레이어 최적화)
COPY requirements.txt .

# 휠 빌드 (바이너리 패키지 캐싱)
RUN pip wheel \
    --no-cache-dir \
    --wheel-dir /wheels \
    -r requirements.txt

# ────────────────────────────────────────────
# Stage 3: production
#   최종 실행 이미지 (최소 사이즈)
# ────────────────────────────────────────────
FROM base AS production

# 빌드 메타데이터 ARG 재선언
ARG BUILD_DATE
ARG GIT_COMMIT

ENV BUILD_DATE=${BUILD_DATE} \
    GIT_COMMIT=${GIT_COMMIT} \
    QUANT_ENV=production \
    CONFIG_PATH=/app/config.yml \
    LOG_DIR=/app/logs \
    DATA_DIR=/app/data \
    RESULTS_DIR=/app/results \
    MODELS_DIR=/app/models

# builder 스테이지에서 휠 복사 후 설치
COPY --from=builder /wheels /wheels
RUN pip install \
    --no-cache-dir \
    --no-index \
    --find-links /wheels \
    /wheels/*.whl \
    && rm -rf /wheels

# 디렉터리 생성 및 권한 설정
RUN mkdir -p \
    /app/logs \
    /app/data/cache \
    /app/data/parquet \
    /app/results/backtest \
    /app/models \
    && chown -R quant:quant /app

# 소스 코드 복사
COPY --chown=quant:quant . /app/

# setup.py 설치 (editable 아닌 일반 설치)
RUN pip install --no-cache-dir -e . 2>/dev/null || true

# 불필요한 파일 제거 (이미지 경량화)
RUN find /app -type f -name "*.pyc" -delete \
    && find /app -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true \
    && find /app -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true \
    && find /app -name ".git" -exec rm -rf {} + 2>/dev/null || true \
    && find /app -name "tests" -type d -exec rm -rf {} + 2>/dev/null || true \
    && find /app -name "*.md" ! -name "README.md" -delete 2>/dev/null || true

# 비루트 사용자로 전환
USER quant

# 포트 노출
EXPOSE 8050   
# Plotly Dash 대시보드
EXPOSE 8080   
# 헬스체크 HTTP 엔드포인트

# 헬스체크
HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# 기본 실행 명령
ENTRYPOINT ["python", "main.py"]
CMD ["--mode", "live", "--config", "/app/config.yml"]

# ────────────────────────────────────────────
# Stage 4: development
#   개발 환경 (테스트 도구 + 주피터 포함)
# ────────────────────────────────────────────
FROM production AS development

# root로 전환하여 개발 도구 설치
USER root

ENV QUANT_ENV=development

RUN pip install --no-cache-dir \
    # 테스트
    pytest==7.4.4 \
    pytest-asyncio==0.23.3 \
    pytest-cov==4.1.0 \
    pytest-mock==3.12.0 \
    hypothesis==6.92.1 \
    # 코드 품질
    black==23.12.1 \
    isort==5.13.2 \
    flake8==7.0.0 \
    mypy==1.8.0 \
    pylint==3.0.3 \
    # 디버깅 / 프로파일링
    ipython==8.18.1 \
    ipdb==0.13.13 \
    line-profiler==4.1.2 \
    memory-profiler==0.61.0 \
    # 주피터
    jupyter==1.0.0 \
    jupyterlab==4.0.10 \
    nbformat==5.9.2 \
    # 문서화
    sphinx==7.2.6 \
    sphinx-rtd-theme==2.0.0

# 개발용 디렉터리
RUN mkdir -p /app/notebooks /app/tests \
    && chown -R quant:quant /app/notebooks /app/tests

USER quant

# 주피터 포트 추가 노출
EXPOSE 8888

# 개발 모드 기본 명령 (대시보드 + 디버그)
CMD ["--mode", "dashboard", "--config", "/app/config.yml", "--log-level", "DEBUG"]
