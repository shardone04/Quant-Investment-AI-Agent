# 🏦 퀀트 AI Agent 마스터 설계도
> **작성일:** 2026-03-03 | **버전:** v1.0 | **목표:** Claude 기반 세계 최고 수준의 퀀트 AI Agent 구축

---

## 📌 전체 아키텍처 개요

```
┌─────────────────────────────────────────────────────────────┐
│                   QUANT AI AGENT SYSTEM                      │
│                                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │  데이터   │  │ 전략엔진  │  │ 리스크   │  │ 실행엔진  │   │
│  │수집/처리  │→ │(알파생성) │→ │관리자   │→ │(주문집행) │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
│       ↑              ↑              ↑              ↑         │
│  ┌─────────────────────────────────────────────────────┐   │
│  │            Claude AI Orchestrator (두뇌)             │   │
│  │   - 전략 선택/조합  - 시장 체제 인식  - 적응형 학습  │   │
│  └─────────────────────────────────────────────────────┘   │
│       ↑                                        ↓            │
│  ┌──────────┐                          ┌──────────────┐    │
│  │실시간모니 │                          │  보고/대시보드│    │
│  │터링/알람  │                          │  (성과분석)  │    │
│  └──────────┘                          └──────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

---

## 🗺️ 전체 개발 로드맵 (Phase별)

### Phase 1: 기반 설계 (이 채팅 페이지) ← 지금 여기
### Phase 2: 데이터 파이프라인 (새 채팅 페이지 #1)
### Phase 3: 전략 엔진 개발 (새 채팅 페이지 #2)
### Phase 4: 리스크 관리 시스템 (새 채팅 페이지 #3)
### Phase 5: AI Orchestrator 연결 (새 채팅 페이지 #4)
### Phase 6: 백테스팅 프레임워크 (Claude Code)
### Phase 7: 대시보드 UI (새 채팅 페이지 #5)
### Phase 8: 통합 및 최적화 (Claude Code)

---

## 📋 Phase별 상세 지시서

---

## 🔷 PHASE 1: 기반 설계 (현재 페이지에서 완료)

### 목적
전체 시스템의 뼈대와 기술 스택 결정

### 기술 스택 결정

| 레이어 | 기술 | 이유 |
|--------|------|------|
| 언어 | Python 3.11+ | 퀀트 생태계 최강 |
| 데이터 | pandas, polars | 고속 시계열 처리 |
| AI/ML | scikit-learn, lightgbm, pytorch | 알파 모델 |
| 백테스팅 | backtrader + 커스텀 엔진 | 유연성 |
| API | FastAPI | 실시간 신호 서빙 |
| DB | PostgreSQL + TimescaleDB | 시계열 최적화 |
| 오케스트레이션 | Claude API (anthropic SDK) | AI 두뇌 |
| 시각화 | Plotly Dash | 인터랙티브 대시보드 |
| 인프라 | Docker + docker-compose | 이식성 |

### 폴더 구조 (최종 목표)
```
quant-ai-agent/
├── 📁 core/
│   ├── orchestrator.py        # Claude AI 두뇌
│   ├── market_regime.py       # 시장 체제 감지
│   └── portfolio_manager.py   # 포트폴리오 관리
├── 📁 data/
│   ├── collectors/            # 데이터 수집기
│   │   ├── price_collector.py
│   │   ├── fundamental_collector.py
│   │   └── sentiment_collector.py
│   ├── processors/            # 데이터 전처리
│   │   ├── feature_engineer.py
│   │   └── normalizer.py
│   └── storage/               # DB 연결
│       └── timescale_client.py
├── 📁 strategies/
│   ├── momentum/              # 모멘텀 전략
│   ├── mean_reversion/        # 평균회귀 전략
│   ├── factor/                # 팩터 전략
│   ├── ml_based/              # ML 기반 전략
│   └── ensemble/              # 앙상블 전략
├── 📁 risk/
│   ├── position_sizer.py      # 포지션 사이징
│   ├── stop_loss.py           # 손절 관리
│   └── portfolio_risk.py      # 포트폴리오 리스크
├── 📁 execution/
│   ├── order_manager.py       # 주문 관리
│   └── broker_adapters/       # 브로커 연결
├── 📁 backtesting/
│   ├── engine.py              # 백테스팅 엔진
│   ├── performance.py         # 성과 측정
│   └── optimizer.py           # 전략 최적화
├── 📁 dashboard/
│   ├── app.py                 # Dash 앱
│   └── components/            # UI 컴포넌트
├── 📁 api/
│   └── main.py                # FastAPI 서버
├── docker-compose.yml
├── requirements.txt
└── config.yml
```

---

## 🔷 PHASE 2: 데이터 파이프라인

### 👉 작업 위치: **새 채팅 페이지 열기**
### 👉 채팅 이름: "퀀트 Agent - Phase2 데이터 파이프라인"

### 새 채팅에 붙여넣을 프롬프트:
```
나는 퀀트 AI Agent를 개발 중입니다. 지금은 데이터 파이프라인 Phase입니다.

다음을 구현해주세요:

1. **멀티소스 데이터 수집기**
   - Yahoo Finance (yfinance) - 주가/재무데이터
   - FRED API - 거시경제 지표
   - 뉴스 감성분석 데이터 (NewsAPI)
   - 대안데이터 (공포탐욕지수, 옵션 Put/Call 비율)

2. **피처 엔지니어링 모듈**
   - 기술적 지표: RSI, MACD, Bollinger Bands, ATR, ADX
   - 팩터: 모멘텀(12-1개월), 밸류(PBR, PER, EV/EBITDA), 퀄리티(ROE, 부채비율), 저변동성
   - 크로스섹셔널 정규화 (Z-score, 백분위수)
   - 시계열 특징: 자기상관, 변동성 클러스터링

3. **데이터 품질 관리**
   - 생존편향 제거 로직
   - 결측치/이상치 처리
   - 데이터 버전 관리

모든 코드는 파일로 생성해주세요. Python, 최신 퀀트 라이브러리 사용.
```

### 산출물
- `data/collectors/` 폴더 전체 코드
- `data/processors/feature_engineer.py`
- `tests/test_data_pipeline.py`

---

## 🔷 PHASE 3: 전략 엔진 개발

### 👉 작업 위치: **새 채팅 페이지 열기**
### 👉 채팅 이름: "퀀트 Agent - Phase3 전략엔진"

### 새 채팅에 붙여넣을 프롬프트:
```
나는 퀀트 AI Agent를 개발 중입니다. 지금은 전략 엔진 Phase입니다.

세계 최고의 퀀트 헤지펀드(Renaissance, Two Sigma, AQR, Citadel)에서 검증된 전략들을 구현해주세요:

1. **모멘텀 전략 모듈** (strategies/momentum/)
   - 듀얼 모멘텀 (Gary Antonacci)
   - 시계열 모멘텀 (TSMOM)
   - 크로스섹셔널 모멘텀
   - 모멘텀 크래시 방어 로직

2. **평균회귀 전략 모듈** (strategies/mean_reversion/)
   - 페어 트레이딩 (Engle-Granger 공적분 검정)
   - 통계적 차익거래
   - 볼린저 밴드 반전

3. **멀티팩터 전략 모듈** (strategies/factor/)
   - AQR 스타일 팩터 모델 (QMJ, HML, SMB, MOM, BAB)
   - 팩터 타이밍 (시장 체제별 팩터 가중치 조정)
   - 팩터 노출도 최적화

4. **ML 기반 전략** (strategies/ml_based/)
   - LightGBM 수익률 예측 모델
   - LSTM 시계열 예측
   - 앙상블 메타모델
   - 피처 중요도 기반 신호 필터링

5. **전략 앙상블** (strategies/ensemble/)
   - 시장 체제에 따른 전략 가중치 동적 조정
   - 상관관계 기반 다각화

모든 전략에 신호 강도(0~1), 방향(Long/Short/Neutral), 신뢰도를 반환하는 표준 인터페이스 구현.
```

### 산출물
- `strategies/` 폴더 전체
- `strategies/base_strategy.py` (추상 기반 클래스)
- 각 전략 모듈 코드

---

## 🔷 PHASE 4: 리스크 관리 시스템

### 👉 작업 위치: **새 채팅 페이지 열기**
### 👉 채팅 이름: "퀀트 Agent - Phase4 리스크관리"

### 새 채팅에 붙여넣을 프롬프트:
```
나는 퀀트 AI Agent를 개발 중입니다. 지금은 리스크 관리 시스템 Phase입니다.

기관급 리스크 관리 시스템을 구현해주세요:

1. **포지션 사이징** (risk/position_sizer.py)
   - Kelly Criterion (Full Kelly, Fractional Kelly)
   - 변동성 타겟팅 (vol targeting)
   - 최대 포지션 한도 (종목별, 섹터별, 전체)

2. **손절/익절 관리** (risk/stop_loss.py)
   - ATR 기반 동적 스탑
   - 시간 기반 스탑
   - 최대 손실 한도 (일별, 주별, 월별)

3. **포트폴리오 리스크** (risk/portfolio_risk.py)
   - VaR / CVaR (Historical, Parametric, Monte Carlo)
   - 최대 낙폭(MDD) 실시간 추적
   - 스트레스 테스트 (2008 금융위기, 2020 코로나 시나리오)
   - 상관관계 리스크 (군집화 분석)

4. **실시간 리스크 모니터링**
   - 리스크 한도 초과시 자동 감소 로직
   - 시장 급변동 감지 (VIX spike, circuit breaker)
   - 레버리지 자동 조절

모든 리스크 메트릭은 실시간으로 계산되어야 합니다.
```

---

## 🔷 PHASE 5: Claude AI Orchestrator (핵심!)

### 👉 작업 위치: **새 채팅 페이지 열기**
### 👉 채팅 이름: "퀀트 Agent - Phase5 AI Orchestrator"

### 새 채팅에 붙여넣을 프롬프트:
```
나는 퀀트 AI Agent를 개발 중입니다. 이것이 가장 핵심인 Claude AI Orchestrator Phase입니다.

Claude API를 사용하여 모든 모듈을 지휘하는 두뇌를 만들어주세요:

1. **시장 체제 감지기** (core/market_regime.py)
   - Bull/Bear/Sideways/Crisis 4가지 체제 분류
   - HMM (Hidden Markov Model) 사용
   - VIX, 수익률 곡선, 신용 스프레드 활용

2. **Claude 기반 전략 선택기** (core/orchestrator.py)
   - 현재 시장 체제 + 각 전략 성과를 Claude에게 전달
   - Claude가 최적 전략 조합과 가중치 결정
   - 프롬프트 엔지니어링: 퀀트 전문가 페르소나
   - Claude의 판단을 JSON으로 파싱하여 실행

3. **적응형 학습 루프**
   - 전략 성과를 DB에 기록
   - 주기적으로 Claude에게 성과 리뷰 요청
   - 워킹하지 않는 전략 비중 자동 감소
   - 새로운 시장 환경 적응

4. **Claude 프롬프트 템플릿**
   - 시장 분석 프롬프트
   - 전략 선택 프롬프트
   - 리스크 판단 프롬프트
   - 성과 리뷰 프롬프트

Anthropic Python SDK 사용, Claude claude-sonnet-4-20250514 모델.
```

---

## 🔷 PHASE 6: 백테스팅 프레임워크

### 👉 작업 위치: **Claude Code** 사용
### 👉 Claude Code에서 실행할 명령:

```bash
# Claude Code 터미널에서 실행
# 1. 프로젝트 폴더 생성
mkdir -p ~/quant-ai-agent
cd ~/quant-ai-agent

# 2. Claude Code에게 다음 지시:
```

### Claude Code에서 요청할 내용:
```
다음 파일들을 생성해주세요:

backtesting/engine.py - 이벤트 기반 백테스팅 엔진
- 슬리피지 모델 (선형, 제곱근 시장충격)
- 거래비용 모델 (수수료, 스프레드)
- 생존편향 없는 유니버스 관리
- 병렬 백테스팅 (multiprocessing)

backtesting/performance.py - 성과 측정
- Sharpe, Sortino, Calmar, Omega 비율
- 최대낙폭, 회복기간
- 롤링 성과 분석
- 벤치마크 대비 알파/베타
- 월별/연도별 수익률 히트맵

backtesting/optimizer.py - 전략 최적화
- Walk-Forward Optimization
- 과최적화 방지 (Out-of-Sample 검증)
- Monte Carlo 강건성 검증
```

---

## 🔷 PHASE 7: 대시보드 UI

### 👉 작업 위치: **새 채팅 페이지**
### 👉 채팅 이름: "퀀트 Agent - Phase7 대시보드"

### 새 채팅에 붙여넣을 프롬프트:
```
나는 퀀트 AI Agent를 개발 중입니다. 지금은 대시보드 UI Phase입니다.

Bloomberg/FactSet 수준의 전문 퀀트 대시보드를 만들어주세요:

1. **메인 대시보드** (Plotly Dash)
   - 실시간 포트폴리오 P&L 차트
   - 포지션 현황 테이블 (종목, 수량, 평균단가, 현재가, 손익)
   - 실시간 리스크 게이지 (VaR, MDD, 샤프비율)

2. **전략 모니터링 패널**
   - 각 전략별 신호 강도 시각화
   - Claude AI가 선택한 전략 가중치 파이차트
   - 시장 체제 표시 (Bull/Bear/Sideways)

3. **성과 분석 패널**
   - 누적수익률 vs 벤치마크 (KOSPI, S&P500)
   - 월별 수익률 히트맵
   - 드로우다운 차트
   - 거래 히스토리 테이블

4. **AI 인사이트 패널**
   - Claude의 현재 시장 분석 텍스트
   - 다음 리밸런싱 추천
   - 리스크 경고 알람

다크모드, 전문적인 퀀트 인터페이스 디자인.
```

---

## 🔷 PHASE 8: 최종 통합

### 👉 작업 위치: **Claude Code**

```
모든 모듈을 통합하는 main.py와 docker-compose.yml을 만들고
전체 시스템을 실행 테스트해주세요.

통합 체크리스트:
- [ ] 데이터 파이프라인 → 전략 엔진 연결
- [ ] 전략 신호 → Claude Orchestrator → 포지션 결정
- [ ] 리스크 관리자가 모든 주문을 필터링
- [ ] 백테스팅으로 전략 검증
- [ ] 대시보드에 실시간 데이터 표시
- [ ] Docker로 전체 실행
```

---

## 📊 구현할 퀀트 전략 상세 목록

### 검증된 팩터 전략 (학술 논문 기반)
| 전략 | 논문/출처 | 예상 연간 알파 |
|------|-----------|----------------|
| 12-1 모멘텀 | Jegadeesh & Titman (1993) | 5-10% |
| 저변동성 이상현상 | Frazzini & Pedersen (2014) BAB | 4-8% |
| 퀄리티 팩터 | Asness et al. QMJ | 3-7% |
| 밸류 (B/P) | Fama & French (1992) | 3-6% |
| 수익성 팩터 | Novy-Marx (2013) | 4-8% |
| 단기 반전 | Lehmann (1990) | 2-5% |

### ML 기반 알파
- **LightGBM 분류기**: 다음달 상위 20% 수익률 종목 예측
- **NLP 감성 팩터**: 뉴스/공시 감성 분석
- **대안데이터 팩터**: 내부자 거래, 옵션 흐름

---

## ⚡ 빠른 시작 가이드 (지금 당장 시작하는 법)

### Step 1: 이 페이지에서 기반 확인 ✅
→ 이 문서를 저장/북마크

### Step 2: Phase 2 시작
1. **새 채팅 페이지** 열기 (claude.ai에서 새 대화)
2. 위의 "Phase 2 프롬프트" 복사하여 붙여넣기
3. 생성된 코드 파일들을 로컬에 저장

### Step 3: Phase 3, 4, 5 순서대로
각 Phase마다 새 채팅 페이지에서 진행

### Step 4: Claude Code 설치
```bash
npm install -g @anthropic-ai/claude-code
claude-code
```
→ Phase 6, 8은 Claude Code에서 진행

### Step 5: Cowork 활용
- 대시보드 디자인 작업 시 Cowork 사용
- 파일 관리 및 버전 관리

---

## 🔑 핵심 설계 원칙

1. **모듈성**: 각 컴포넌트는 독립적으로 테스트/교체 가능
2. **견고성**: 모든 곳에 예외처리, 로깅, 재시도 로직
3. **확장성**: 새로운 전략을 플러그인처럼 추가 가능
4. **투명성**: Claude의 모든 결정은 로그로 추적
5. **안전성**: 리스크 관리자가 모든 주문의 최후 관문

---

## 📞 각 Phase 완료 후 다음 행동

각 Phase 완료 시:
1. 생성된 코드를 `quant-ai-agent/` 폴더에 저장
2. 이 마스터 플랜 문서에서 해당 Phase 체크
3. 다음 Phase 프롬프트로 진행

---

## ✅ 전체 진행 체크리스트

- [x] Phase 1: 기반 설계 (현재 완료)
- [ ] Phase 2: 데이터 파이프라인
- [ ] Phase 3: 전략 엔진
- [ ] Phase 4: 리스크 관리
- [ ] Phase 5: AI Orchestrator
- [ ] Phase 6: 백테스팅 (Claude Code)
- [ ] Phase 7: 대시보드
- [ ] Phase 8: 통합 (Claude Code)

---

*이 문서는 전체 프로젝트의 나침반입니다. 항상 이 문서를 참고하여 일관성을 유지하세요.*
