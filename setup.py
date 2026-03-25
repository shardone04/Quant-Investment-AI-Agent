from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
#  Quant AI Agent — 프로젝트 패키지 설정
#  Phase 8: 최종 통합
#  버전: 8.0.0
# ============================================================

from pathlib import Path
from setuptools import find_packages, setup

# ────────────────────────────────────────────
# 메타데이터
# ────────────────────────────────────────────
HERE = Path(__file__).parent.resolve()

# README 읽기
long_description = ""
readme_path = HERE / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text(encoding="utf-8")

# 버전 읽기 (단일 소스 관리)
version = "8.0.0"
version_path = HERE / "quant_agent" / "__version__.py"
if version_path.exists():
    _ns: dict = {}
    exec(version_path.read_text(encoding="utf-8"), _ns)  # noqa: S102
    version = _ns.get("__version__", version)

# requirements.txt → install_requires 파싱
def parse_requirements(filename: str = "requirements.txt") -> list[str]:
    req_path = HERE / filename
    if not req_path.exists():
        return []
    reqs: list[str] = []
    for line in req_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        # 주석·빈 줄·섹션 헤더 제외
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        reqs.append(line)
    return reqs


# ────────────────────────────────────────────
# 선택적 의존성 (extras)
# ────────────────────────────────────────────
extras_require = {
    # 개발 / 테스트
    "dev": [
        "pytest>=7.4.4",
        "pytest-asyncio>=0.23.3",
        "pytest-cov>=4.1.0",
        "pytest-mock>=3.12.0",
        "hypothesis>=6.92.1",
        "black>=23.12.1",
        "isort>=5.13.2",
        "flake8>=7.0.0",
        "mypy>=1.8.0",
        "pylint>=3.0.3",
        "ipython>=8.18.1",
        "ipdb>=0.13.13",
        "line-profiler>=4.1.2",
        "memory-profiler>=0.61.0",
    ],
    # 주피터 노트북
    "notebook": [
        "jupyter>=1.0.0",
        "jupyterlab>=4.0.10",
        "nbformat>=5.9.2",
        "nbconvert>=7.14.0",
    ],
    # GPU 가속 (CUDA)
    "gpu": [
        "torch>=2.1.2+cu121",
        "cupy-cuda12x>=12.3.0",
    ],
    # 분산 처리
    "distributed": [
        "ray[tune]>=2.9.1",
        "celery>=5.3.6",
        "dask>=2024.1.0",
    ],
    # 모니터링
    "monitoring": [
        "prometheus-client>=0.19.0",
        "opentelemetry-api>=1.22.0",
        "opentelemetry-sdk>=1.22.0",
        "grafana-client>=3.6.0",
    ],
    # 문서화
    "docs": [
        "sphinx>=7.2.6",
        "sphinx-rtd-theme>=2.0.0",
        "myst-parser>=2.0.0",
    ],
}

# "all" = 모든 extras (gpu 제외 — CUDA 환경 의존)
extras_require["all"] = sorted(
    {pkg for key, pkgs in extras_require.items() if key != "gpu" for pkg in pkgs}
)


# ────────────────────────────────────────────
# setup() 호출
# ────────────────────────────────────────────
setup(
    # ── 기본 메타데이터 ──────────────────────
    name="quant-agent",
    version=version,
    description="Claude AI 기반 알고리즘 트레이딩 시스템 — Phase 8 최종 통합",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Quant Agent Team",
    author_email="quant-agent@example.com",
    license="MIT",
    url="https://github.com/your-org/quant-agent",
    project_urls={
        "Bug Tracker":  "https://github.com/your-org/quant-agent/issues",
        "Documentation": "https://quant-agent.readthedocs.io",
        "Source Code":  "https://github.com/your-org/quant-agent",
        "Changelog":    "https://github.com/your-org/quant-agent/blob/main/CHANGELOG.md",
    },

    # ── 분류 (PyPI 메타데이터) ───────────────
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3 :: Only",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Typing :: Typed",
    ],
    keywords=[
        "quantitative finance",
        "algorithmic trading",
        "claude ai",
        "anthropic",
        "backtesting",
        "portfolio optimization",
        "risk management",
        "machine learning",
        "momentum strategy",
        "factor investing",
    ],

    # ── 파이썬 버전 제한 ─────────────────────
    python_requires=">=3.11",

    # ── 패키지 탐색 ──────────────────────────
    packages=find_packages(
        exclude=[
            "tests",
            "tests.*",
            "notebooks",
            "notebooks.*",
            "docs",
            "docs.*",
            "scripts",
            "scripts.*",
            "infra",
            "infra.*",
        ]
    ),
    package_dir={"": "."},

    # ── 패키지 데이터 포함 ───────────────────
    include_package_data=True,
    package_data={
        "quant_agent": [
            "py.typed",                    # PEP 561 타입 정보
        ],
        "dashboard": [
            "assets/*.css",
            "assets/*.js",
            "assets/*.ico",
        ],
        "backtesting": [
            "templates/*.html",
            "templates/*.jinja2",
        ],
        "core": [
            "prompts/*.txt",
            "prompts/*.jinja2",
        ],
    },

    # ── 의존성 ───────────────────────────────
    install_requires=parse_requirements("requirements.txt"),
    extras_require=extras_require,

    # ── CLI 엔트리 포인트 ────────────────────
    entry_points={
        "console_scripts": [
            # 메인 CLI
            "quant-agent=main:main",

            # 모드별 단축 명령어
            "quant-live=main:main_live",
            "quant-backtest=main:main_backtest",
            "quant-dashboard=main:main_dashboard",
            "quant-full=main:main_full",

            # 유틸리티 명령어
            "quant-data=data_pipeline.cli:main",
            "quant-optimize=backtesting.optimizer:main",
            "quant-report=backtesting.report:main",
            "quant-health=core.health:main",
        ],
    },

    # ── 추가 설정 ────────────────────────────
    zip_safe=False,             # C 확장 포함 패키지 — zip 불가
    platforms=["any"],
)
