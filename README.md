# 부산 지하철 혼잡도 예측 플랫폼 (Busan Metro Congestion Platform)

> 외부 요인(기상, 축제, 공휴일)을 반영한 머신러닝/딥러닝 기반 부산 지하철 혼잡도 예측 시스템

---

## 1. 프로젝트 개요 (Overview)

본 프로젝트는 부산 공공데이터(역별/시간대별 승하차 인원, 축제·전시 일정), 기상청 단기예보 및 한국천문연구원 특일 정보(공휴일) 데이터를 결합하여, 기상 악화·공휴일·대규모 축제 등 비정기적 외부 요인에 대응하는 부산 지하철 혼잡도 예측 플랫폼을 구축합니다.

---

## 2. 빠른 시작 가이드 (Quick Start)

### 2.1 로컬 개발 환경 구성 (`uv` 기반)
로컬 개발 환경에서는 Docker 없이 `uv`를 통해 개발 및 검증을 진행할 수 있습니다.

```bash
# 1. uv를 통한 가상환경 생성 및 의존성 설치
uv sync --extra dev

# 2. 공공데이터 API 키 설정
cp .env.template .env
# .env 파일을 열어 data.go.kr에서 발급받은 PUBLIC_DATA_PORTAL_KEY를 입력합니다.

# 3. 코드 스타일, 린트 및 단위 테스트 검증
uv run ruff check .
uv run ruff format --check .
uv run pytest tests/ -v
```

### 2.2 공공데이터 수집 및 참조 마스터 구축 (`scripts/`)
원천 API 수집과 참조 마스터 테이블 생성은 `scripts/` 하위 CLI 스크립트로 실행합니다.

```bash
# 1. 공공데이터 OpenAPI 원천 수집 (.env의 PUBLIC_DATA_PORTAL_KEY 필요)
uv run python scripts/fetch_weather_forecast_api.py
uv run python scripts/fetch_busan_events_api.py
uv run python scripts/fetch_calendar_holidays_api.py

# 2. 참조 마스터 테이블 생성 (data/reference/*.parquet)
uv run python scripts/build_station_master.py
uv run python scripts/build_station_weather_grid.py
uv run python scripts/build_calendar_master.py
```

### 2.3 운영 파이프라인 실행 (`busan-metro`)

E2E 파이프라인은 모델 학습 및 평가를 수행하는 `train` 서브커맨드와 추론 서빙을 위한 `predict` 서브커맨드를 제공합니다 (서브커맨드 생략 시 기본 `train` 모드로 동작합니다).

#### 모델 학습 및 평가 (`train`)
```bash
# 1. 전체 데이터 대상 2-Tier(Random Forest + LightGBM) 학습·평가 및 승격 게이트
uv run busan-metro train

# 2. 사용자 지정 1년 단위 시계열 구간 분할 실행 (종료일 생략 시 시작일 + 1년 자동 계산)
uv run busan-metro train --train-start 2023-06-01 --val-start 2024-06-01 --test-start 2025-06-01

# 3. 전처리 단계만 실행 (--step preprocess | train_eval | all)
uv run busan-metro train --step preprocess
```

#### 배치 추론 (`predict`)
운영 모델은 날짜 정보와 지하철 승하차 실적만 사용합니다. 주 모델(Tier 1b)은 달력·역별 평균 프로파일과 예측일의 같은 요일 1년 전 실적을 입력으로 쓰고, 1년 전 실적이 아직 공개되지 않은 날은 같은 자리에 2년 전 실적을 넣습니다. 실적이 없는 역은 달력·평균 프로파일만 쓰는 Tier 0으로 예측합니다.

```bash
# 오늘부터 '마지막 실적일 + 728일'과 달력 마스터 말일 중 이른 날까지 예측 (기본값)
uv run busan-metro predict

# 기간 지정 (마지막 실적일 + 728일을 넘는 종료일은 거부)
uv run busan-metro predict --start-date 2027-01-01 --days 30
```

### 2.4 연구 파이프라인 실행 (모델 구조 개선 비교 평가)
운영 피처 기준 v1.0-baseline 대비 D-2 과거 실적 Fast-Track 및 168시간→24시간 Seq2Seq LSTM 모델의 홀드아웃 비교 평가와 결과 표 생성을 수행합니다.

```bash
# 1. 전체 홀드아웃 모델 비교 평가 및 결과 리포트(JSON·Markdown) 생성
uv run python scripts/run_optuna_2track_ablation.py

# 2. 피처 파일 경로 지정 실행
uv run python scripts/run_optuna_2track_ablation.py --feature-path data/features/metro_features_operational.parquet

# 3. 저장된 결과 JSON 기반 Markdown 표만 재생성
uv run python scripts/run_optuna_2track_ablation.py --tables-only
```

### 2.5 예측 조회 API · WebUI · 자연어 AUI 실행
배치 추론 저장소(`artifacts/predictions/predictions.parquet`)와 로컬 Ollama(`gemma4:12b`)를 사용합니다.

```bash
uv run uvicorn busan_metro_congestion.api.app:app --host 127.0.0.1 --port 8000
```

브라우저에서 `http://127.0.0.1:8000/`을 열면 WebUI(`/ui/`)로 이동합니다. 화면 구성과 데이터 출처는 [web/README.md](./web/README.md)를 참고합니다.

### 2.6 GPU 배치 환경 실행 (Docker Compose)
Docker 환경에서 격리 실행할 때 사용합니다:
```bash
docker compose -f docker/docker-compose.yml up --build
```

---

## 3. 프로젝트 문서 링크

* [DIRECTORY_STRUCTURE.md](./docs/DIRECTORY_STRUCTURE.md): 디렉터리 구조 및 모듈 매핑 명세
* [API_SPEC.md](./docs/API_SPEC.md): 사전 추론 예측 결과 조회 REST API 명세
* [web/README.md](./web/README.md): WebUI 실행 가이드 및 화면별 데이터 출처
* [CONTRIBUTING.md](./CONTRIBUTING.md): 협업 브랜치 전략, 커밋 컨벤션, PR 규칙
* [AGENTS.md](./AGENTS.md): AI 에이전트를 위한 개발 가이드라인
