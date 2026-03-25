# 🗂️ Quant AI Agent — 백업 스냅샷

**백업 날짜:** 2026-03-09
**버전:** Phase 8 — 최종 통합 (v8.0.0)
**백업 생성:** 자동 백업 스크립트 (Claude Cowork)

---

## 📦 백업 포함 파일 목록

| 항목 | 유형 | 파일 수 | 비고 |
|------|------|---------|------|
| `main.py` | 진입점 | 1 | 실행 모드 분기 (live / backtest / dashboard / full) |
| `config.yml` | 설정 | 1 | 전략·데이터·리스크 전체 파라미터 |
| `.env.backup` | 환경변수 | 1 | **API 키 마스킹 처리** (원본 `.env` 아님) |
| `core/` | 코어 엔진 | 6 .py | 오케스트레이터·시장국면·포트폴리오 구성 |
| `strategies/` | 전략 | 18 .py | 5개 전략군 전체 |
| `risk/` | 리스크 | 5 .py | 포지션 사이징·손절·포트폴리오 리스크 |
| `backtesting/` | 백테스팅 | 5 .py | 엔진·옵티마이저·성과 분석 |

> ⚠️ `.env.backup`은 키 구조 확인용입니다. 실제 API 키는 원본 `.env`를 사용하세요.

---

## 🔄 이번 버전 주요 변경사항

### `core/` — 핵심 엔진

**`orchestrator.py`** _(최종 수정: 2026-03-09 01:48)_
- Phase 8 통합 오케스트레이터로 리팩터링 완료
- `MarketRegimeDetector`, `StrategySelector`, `PortfolioConstructor` 세 서브시스템을 단일 실행 루프에서 통합 관리
- 시그널 핸들러(`SIGINT`/`SIGTERM`) 추가 — 그레이스풀 셧다운 지원
- 멀티스레딩 기반 실시간 사이클 실행 구조 도입

**`market_regime.py`** _(최종 수정: 2026-03-09 01:41)_
- `MarketRegime` Enum: `BULL / BEAR / SIDEWAYS / CRISIS / RECOVERY` 5단계 국면 정의
- `MarketRegimeDetector`: VIX·이동평균·변동성 기반 자동 국면 감지
- `NumpyEncoder` 공통 유틸 모듈(`utils.common`)로 분리 이전

**`strategy_selector.py`** _(최종 수정: 2026-03-09 01:41)_
- `AVAILABLE_STRATEGIES` 레지스트리에 5개 전략 등록 (momentum, mean_reversion, factor, ml, ensemble)
- `StrategyPerformance` 데이터클래스 기반 성과 추적
- 시장 국면별 전략 가중치 동적 조정 로직 추가

**`portfolio_constructor.py`**
- `Signal` 데이터클래스 표준화 (방향·신뢰도·메타데이터 포함)
- `PortfolioConstruction` 결과 객체에 목표 비중·리밸런싱 트리거 포함

**`prompts.py`**
- Claude API 호출용 프롬프트 템플릿 모듈화
  - `market_analysis_prompt` — 시장 분석
  - `risk_assessment_prompt` — 리스크 평가
  - `performance_review_prompt` — 성과 리뷰
  - `anomaly_detection_prompt` — 이상 감지
- `extract_and_validate_json()` 헬퍼: LLM 응답에서 JSON 안전 추출

---

### `strategies/` — 전략 모듈

**`base_strategy.py`** _(최종 수정: 2026-03-09 01:43)_
- `Direction` Enum (`LONG / SHORT / FLAT`) 통합
- `fit()` 선행 상태 관리 미흡 이슈 확인됨 → 다음 버전에서 `is_fitted` 플래그 도입 예정
- Feature Engineering 출력 DataFrame을 표준 입력으로 받는 인터페이스 정의

**`momentum/dual_momentum.py`** _(최종 수정: 2026-03-08 21:26)_
- Absolute / Relative Momentum 분리 계산 로직 개선
- 안전자산 전환 임계값 파라미터화

**`momentum/time_series_momentum.py`** _(최종 수정: 2026-03-09 01:52)_
- 룩백 기간 다중 슬롯 지원 (1M / 3M / 6M / 12M)

**`mean_reversion/pairs_trading.py`** _(최종 수정: 2026-03-08 21:26)_
- Engle-Granger 공적분 검정 기반 페어 선정 로직
- ⚠️ `fit()` 미실행 시 WARNING 발생하는 버그 잔존 — 수정 필요

**`ml_based/lgbm_predictor.py`** _(최종 수정: 2026-03-09 01:51)_
- LightGBM 기반 방향성 예측 모델
- Walk-forward 검증 구조 도입

**`ensemble/strategy_combiner.py`** _(최종 수정: 2026-03-08 16:05)_
- 5개 전략 신호 가중 앙상블 (Sharpe 기반 동적 가중)
- 이번 주 백테스트 성공률 가장 높음 (Sharpe 1.31 기록)

---

### `risk/` — 리스크 관리

**`risk_manager.py`** _(최종 수정: 2026-03-09 01:57)_
- 기관급 리스크 오케스트레이터로 전면 재작성
- 통합 기능: `position_sizer` / `stop_loss` / `portfolio_risk` 단일 진입점 관리
- VIX 스파이크 감지 + 변동성 국면 전환 자동 포지션 감소
- DuckDB 기반 리스크 이벤트 영속화
- `logs/alerts.log` 전용 알람 로거 분리

**`position_sizer.py`**
- Kelly Criterion 기반 최적 포지션 크기 계산
- 최대 포지션 한도 클리핑 적용

**`stop_loss.py`**
- ATR 기반 동적 손절 레벨 설정
- Trailing Stop 지원

**`portfolio_risk.py`**
- VaR (Value at Risk) 및 CVaR 계산
- 포트폴리오 상관관계 모니터링

---

### `backtesting/` — 백테스팅 엔진

**`engine.py`** _(최종 수정: 2026-03-09 01:42)_
- `ProcessPoolExecutor` 기반 병렬 백테스트 실행
- `uuid` 기반 개별 실행 ID 추적
- 커미션·슬리피지 모델 파라미터화

**`optimizer.py`** _(최종 수정: 2026-03-09 01:42)_
- Grid Search / Random Search 하이퍼파라미터 최적화
- Walk-forward 검증 통합

**`performance.py`** _(최종 수정: 2026-03-09 01:42)_
- Sharpe / Sortino / Calmar / Omega 비율 계산
- Max Drawdown 기간·복구 기간 분석
- 월별·연간 수익률 집계

**`report.py`**
- 백테스트 결과 JSON 직렬화 (`NumpyEncoder` 활용)
- `results/backtest_metrics.json` 포맷 생성

---

## ⚠️ 알려진 이슈 (Known Issues)

| 모듈 | 이슈 | 심각도 |
|------|------|--------|
| `strategies/mean_reversion/pairs_trading.py` | `fit()` 미실행 시 WARNING 반복 (주간 751건) | 중 |
| `quant_agent.main` (트레이딩 사이클) | 전략 객체 미초기화 상태에서 속성 접근 오류 (주간 1,005건) | 높음 |
| `data_pipeline.collectors.fred_collector` | SSL 인증서 오류로 FRED 데이터 수집 실패 (주간 332건) | 높음 |
| `backtesting/engine.py` | DuckDB UPSERT 컬럼 수 불일치 (`Binder Error`) | 중 |
| `feature_engineering.base` | `transform()` 호출 전 `fit()` 누락 (22건) | 낮음 |

---

## 📊 이번 버전 백테스트 성과 요약

| 전략 | Sharpe | Total Return | Max Drawdown |
|------|--------|--------------|--------------|
| ensemble | **1.3083** | +3.09% | -1.60% |
| mean_reversion | -0.2307 | -0.70% | -2.13% |
| ml | -0.9321 | -8.36% | -11.58% |
| momentum | 0.0 | 미실행 | — |
| factor | 0.0 | 미실행 | — |

> 데이터 출처: `results/archive/20260309/backtest_metrics.json`

---

## 🔧 복원 방법

```bash
# 이 백업에서 복원
BACKUP_DIR="backup/20260309"
cp $BACKUP_DIR/main.py .
cp $BACKUP_DIR/config.yml .
cp -r $BACKUP_DIR/core/ .
cp -r $BACKUP_DIR/strategies/ .
cp -r $BACKUP_DIR/risk/ .
cp -r $BACKUP_DIR/backtesting/ .
# .env는 원본을 사용하세요 (.env.backup은 마스킹된 참조용)
```

---

*이 README는 백업 시점(2026-03-09)의 코드 상태를 기반으로 자동 생성되었습니다.*
