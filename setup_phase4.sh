#!/usr/bin/env bash
# ============================================================
#  setup_phase4.sh  ─  Phase 4 리스크 관리 시스템 설치 스크립트
#  사용법: bash setup_phase4.sh [--dev] [--no-demo]
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RISK_DIR="${SCRIPT_DIR}/risk"

GREEN="\033[0;32m"; YELLOW="\033[1;33m"; RED="\033[0;31m"; NC="\033[0m"
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

RUN_DEMO=true
DEV_MODE=false
for arg in "$@"; do
  case "$arg" in
    --no-demo) RUN_DEMO=false ;;
    --dev)     DEV_MODE=true  ;;
  esac
done

# ────────────────────────────────────────────
# 1. risk/ 디렉터리 & __init__.py 생성
# ────────────────────────────────────────────
info "risk/ 패키지 디렉터리 확인 중..."
mkdir -p "${RISK_DIR}"

cat > "${RISK_DIR}/__init__.py" << 'INIT_PY'
"""
risk/  ─  Phase 4 리스크 관리 패키지
  position_sizer  : Kelly / VolTarget / 한도 관리
  stop_loss       : ATR / Time / MaxLoss / Trailing 스탑
  portfolio_risk  : VaR / CVaR / MDD / 스트레스 / 상관관계 / 레버리지
  risk_manager    : 통합 오케스트레이터
"""
from .position_sizer import (
    PositionSizer, KellyConfig, KellyMode,
    VolTargetConfig, PositionLimits, SizingResult,
)
from .stop_loss import (
    StopLossManager, ATRStopConfig, TimeStopConfig,
    MaxLossConfig, TrailingStopConfig,
    PositionState, StopLossDecision,
)
from .portfolio_risk import (
    PortfolioRiskManager, VaRConfig, MDDConfig,
    StressTestConfig, CorrelationConfig, LeverageConfig,
    PortfolioRiskReport,
)
from .risk_manager import (
    RiskManager, RiskManagerConfig,
    RiskLevel, ActionType, RiskEvent, RiskDecision,
)

__all__ = [
    "PositionSizer", "KellyConfig", "KellyMode",
    "VolTargetConfig", "PositionLimits", "SizingResult",
    "StopLossManager", "ATRStopConfig", "TimeStopConfig",
    "MaxLossConfig", "TrailingStopConfig",
    "PositionState", "StopLossDecision",
    "PortfolioRiskManager", "VaRConfig", "MDDConfig",
    "StressTestConfig", "CorrelationConfig", "LeverageConfig",
    "PortfolioRiskReport",
    "RiskManager", "RiskManagerConfig",
    "RiskLevel", "ActionType", "RiskEvent", "RiskDecision",
]
INIT_PY
info "__init__.py 생성 완료"

# ────────────────────────────────────────────
# 2. 의존성 설치
# ────────────────────────────────────────────
info "Python 패키지 의존성 설치 중..."

PACKAGES="numpy pandas scipy"
OPTIONAL="duckdb rich"

python3 -m pip install ${PACKAGES} --quiet --break-system-packages 2>/dev/null || \
  python3 -m pip install ${PACKAGES} --quiet || \
  error "필수 패키지 설치 실패: ${PACKAGES}"
info "필수 패키지 설치 완료: ${PACKAGES}"

for pkg in ${OPTIONAL}; do
  python3 -m pip install "${pkg}" --quiet --break-system-packages 2>/dev/null || \
    python3 -m pip install "${pkg}" --quiet 2>/dev/null || \
    warn "${pkg} 설치 실패 (선택 패키지, 기능 일부 제한)"
done

if "${DEV_MODE}"; then
  info "[DEV] pytest / mypy / black 설치 중..."
  python3 -m pip install pytest mypy black --quiet --break-system-packages 2>/dev/null || true
fi

# ────────────────────────────────────────────
# 3. 파일 존재 확인
# ────────────────────────────────────────────
info "리스크 모듈 파일 존재 여부 확인..."
REQUIRED_FILES=(
  "${RISK_DIR}/position_sizer.py"
  "${RISK_DIR}/stop_loss.py"
  "${RISK_DIR}/portfolio_risk.py"
  "${RISK_DIR}/risk_manager.py"
)

ALL_OK=true
for f in "${REQUIRED_FILES[@]}"; do
  if [[ -f "${f}" ]]; then
    info "  ✅  $(basename ${f})"
  else
    warn "  ❌  $(basename ${f}) 파일 없음"
    ALL_OK=false
  fi
done

"${ALL_OK}" || error "일부 필수 파일이 없습니다. 파일을 먼저 생성하세요."

# ────────────────────────────────────────────
# 4. 문법 검증 (py_compile)
# ────────────────────────────────────────────
info "Python 문법 검증 중..."
for f in "${REQUIRED_FILES[@]}"; do
  python3 -m py_compile "${f}" && info "  ✅  syntax OK: $(basename ${f})" \
    || error "문법 오류: ${f}"
done

# ────────────────────────────────────────────
# 5. 단위 스모크 테스트
# ────────────────────────────────────────────
info "스모크 테스트 실행 중..."

python3 - << 'SMOKE'
import sys, pathlib, os
sys.path.insert(0, str(pathlib.Path(__file__).parent if '__file__' in dir() else pathlib.Path('.')))
import numpy as np, pandas as pd
from datetime import date, timedelta

# position_sizer
from risk.position_sizer import PositionSizer, KellyConfig, KellyMode, VolTargetConfig, PositionLimits
rng = np.random.default_rng(0)
ret = pd.Series(rng.normal(6e-4, 0.015, 400))
prices = pd.Series(150 * np.cumprod(1 + ret.values))
sizer = PositionSizer(KellyConfig(mode=KellyMode.HALF), VolTargetConfig(), PositionLimits())
r = sizer.size('TEST', prices, ret, 0.8, 1.0, 1_000_000, float(prices.iloc[-1]))
assert r.final_fraction >= 0, "position_sizer 실패"
print("  ✅  position_sizer OK")

# stop_loss
from risk.stop_loss import StopLossManager, ATRStopConfig, TimeStopConfig, MaxLossConfig, TrailingStopConfig, PositionState
close = pd.Series(200 * np.cumprod(1 + rng.normal(3e-4, 0.015, 60)))
high  = close * 1.005; low = close * 0.995
pos = PositionState('X', float(close.iloc[0]), date.today()-timedelta(60), 1, holding_days=60)
mgr = StopLossManager(ATRStopConfig(), TimeStopConfig(max_holding_days=30), MaxLossConfig(), TrailingStopConfig())
mgr.register_position(pos)
dec = mgr.check('X', float(close.iloc[-1]), high, low, close)
assert hasattr(dec, 'should_close'), "stop_loss 실패"
print("  ✅  stop_loss OK")

# portfolio_risk
from risk.portfolio_risk import PortfolioRiskManager
n, d = 4, 252
tickers = ['A','B','C','D']
corr = np.full((n,n), 0.4); np.fill_diagonal(corr, 1.0)
raw = rng.normal(4e-4, 0.013, (d, n)) @ np.linalg.cholesky(corr).T
ret_df = pd.DataFrame(raw, columns=tickers)
p_ret = ret_df.mean(axis=1)
eq = pd.Series(1e6 * np.cumprod(1 + p_ret.values))
report = PortfolioRiskManager().run_full_report(p_ret, eq, 1e7)
assert 'var_95_hist' in report.summary, "portfolio_risk 실패"
print("  ✅  portfolio_risk OK")

# risk_manager
from risk.risk_manager import RiskManager, RiskManagerConfig
rm = RiskManager(config=RiskManagerConfig(), db_path=':memory:')
results = rm.run_full_risk_check(p_ret, eq, 1e7, current_leverage=1.0,
                                  returns_matrix=ret_df)
assert 'overall_risk_level' in results['summary'], "risk_manager 실패"
print("  ✅  risk_manager OK")
print("\n  🎉  모든 스모크 테스트 통과!")
SMOKE

# ────────────────────────────────────────────
# 6. (선택) 데모 실행
# ────────────────────────────────────────────
if "${RUN_DEMO}"; then
  info "CLI 데모 실행 (--no-demo 옵션으로 건너뛸 수 있습니다)..."
  echo ""
  python3 "${RISK_DIR}/risk_manager.py" --scenario stress --vix 35 --n-days 300
fi

# ────────────────────────────────────────────
# 완료
# ────────────────────────────────────────────
echo ""
echo -e "${GREEN}============================================================${NC}"
echo -e "${GREEN}  Phase 4 리스크 관리 시스템 설치 완료 ✅${NC}"
echo -e "${GREEN}============================================================${NC}"
echo ""
echo "  사용 예시:"
echo "    python3 -m risk.position_sizer --ticker AAPL --method combined"
echo "    python3 -m risk.stop_loss      --ticker AAPL --atr-mult 2.0"
echo "    python3 -m risk.portfolio_risk --n-assets 6  --leverage 1.2"
echo "    python3 -m risk.risk_manager   --scenario stress --vix 35"
echo ""
echo "  패키지 import:"
echo "    from risk import RiskManager, RiskManagerConfig"
echo "    from risk import PositionSizer, StopLossManager, PortfolioRiskManager"
echo ""
