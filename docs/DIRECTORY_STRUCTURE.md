# 프로젝트 디렉터리 구조 및 모듈 명세 (DIRECTORY_STRUCTURE.md)

> 설계 원칙: 폴더 깊이(depth)를 최대 2단계로 제한하며, 역할이 모호한 공통 폴더를 지양하고 직관적인 도메인 분리를 준수합니다.

---

```text
busan-metro-congestion/
│
├── .github/
│   ├── ISSUE_TEMPLATE/            # GitHub Issue 템플릿 (feat.md, fix.md, docs_chore.md)
│   ├── workflows/
│   │   ├── ci.yml                 # GitHub Actions CI 워크플로우 (uv 기반 린트/포맷 및 pytest 테스트 검증)
│   │   ├── sync-and-train.yml     # 일일 01:00 KST 수집·드리프트 진단·조건부 GPU 학습 및 승격 워크플로우
│   │   ├── batch-predict.yml      # 일일 05:00 KST 및 승격 직후 2-Tier 배치 추론 워크플로우
│   │   └── deploy-webui.yml       # web/ 변경 시 GitHub Pages 배포 (API 공개 주소 WEBUI_API_ORIGIN 주입)
│   └── pull_request_template.md   # GitHub PR 체크리스트 템플릿
│
├── .dockerignore                  # Docker 이미지 빌드 제외 대상 정의
├── .env.template                  # 공공데이터포털·Gemini API 키 환경변수 템플릿
├── .gitattributes                 # 줄바꿈(LF) 통일 및 데이터·바이너리 파일 보존 규칙
├── .gitignore                     # 대용량 데이터, 모델 가중치, 캐시 격리 및 추적 규칙
├── AGENTS.md                      # AI 에이전트 및 기여자 코딩 표준 가이드
├── CLAUDE.md                      # Claude Code 진입점 (AGENTS.md 참조)
├── CONTRIBUTING.md                # 협업 브랜치 전략, 커밋 컨벤션, PR 규칙
├── README.md                      # 프로젝트 개요 및 빠른 시작 가이드
├── pyproject.toml                 # 의존성 패키지 명세, 도구 설정 및 CLI 콘솔 스크립트 정의
├── uv.lock                        # 패키지 버전 고정 락파일
│
├── configs/                       # 파이프라인 전역 실행 및 하이퍼파라미터 YAML 설정
│   └── config.yaml                # 파이프라인 기본 실행 설정 파일
│
├── busan_metro_congestion/        # 핵심 파이썬 소스 패키지
│   ├── __init__.py
│   ├── config.py                  # 프로젝트 전역 경로(PROJECT_ROOT/CONFIGS_DIR), 디바이스 및 시드 설정
│   ├── run_pipeline.py            # E2E 배치 파이프라인 실행 진입점 (CLI 스크립트 매핑)
│   │
│   ├── preprocess/                # 데이터 소스별 전처리 모듈
│   │   ├── __init__.py
│   │   ├── subway.py              # 지하철 승하차 데이터 정제 및 시간대별 통행 압력/혼잡도 산출
│   │   ├── weather.py             # 기상청 단기예보 정제 및 결측 보정
│   │   ├── festival.py            # 부산 축제 정보 1.5km 반경 공간 매핑
│   │   ├── features.py            # 데이터 결합, Cyclical/Target 인코딩 및 최종 Parquet 출력
│   │   ├── gap_safe.py            # 역별 기저 프로파일 인코더 및 실적 공백 77일 기준 과거 실적 피처(비교 실험·LSTM용)
│   │   └── same_week.py           # 운영 주 모델 입력: 같은 요일 1년 전·2년 전 실적 및 행별 적격 마스크
│   │
│   ├── modeling/                  # 머신러닝/딥러닝 모델링, 평가 및 배치 추론 모듈
│   │   ├── __init__.py
│   │   ├── baseline.py            # Fast Track: Random Forest / LightGBM 회귀 모델 학습
│   │   ├── day_ahead_net.py       # Day-Ahead 신경망 (Bi-LSTM, Seq2Seq LSTM; 비교 실험용, 운영 미사용)
│   │   ├── ensemble.py            # Random Forest + LightGBM 가중 결합(운영) 및 LSTM 결합(비교 실험)
│   │   ├── metrics.py             # 논문 평가 지표 함수 (MAE, RMSE, R², Pearson r, WAPE, Peak MAE)
│   │   ├── promotion_gate.py      # Champion vs Challenger 진단 및 3구간 승격 게이트
│   │   └── predict.py             # 2-Tier 행별 자동 라우팅 배치 추론, 스키마 검증 및 원자적 저장
│   │
│   ├── api/                       # 사전 추론 예측 결과 조회 및 자연어 AUI REST API (FastAPI, /api/v1)
│   │   ├── __init__.py
│   │   ├── app.py                 # create_app() 앱 팩토리, 라우트 정의 및 WebUI(/ui) 정적 제공
│   │   ├── aui.py                 # Skill 기반 자연어 질의응답(Ollama·Gemini 질문별 선택, Stateless + 세션 격리, 도구 실행부 교체 가능)
│   │   ├── tools.py               # AUI·MCP 공용 읽기 전용 조회 도구 레지스트리(이름·JSON Schema·실행 함수)
│   │   ├── prompting.py           # AUI·MCP 공용 런타임 프롬프트(현재 시각·달력표·model-info·도구 규칙)
│   │   ├── mcp_server.py          # 조회 도구 MCP 서버(stdio 콘솔 스크립트 busan-metro-mcp, /mcp Streamable HTTP 토큰 인증)
│   │   ├── llm_gemini.py          # 자연어 AUI Gemini API 백엔드(REST generateContent, GEMINI_API_KEY 로더)
│   │   ├── interpolation.py       # 시간대 예측의 분 단위 보간(구간 중앙 기준 PCHIP, WebUI와 같은 규칙)
│   │   ├── predictions.py         # predictions.parquet 로드·스키마 검증·조회·혼잡 등급 경계 (mtime 기반 재로드)
│   │   ├── network.py             # 운행일 하루 전 역 시간대 예측 일괄 조회 (WebUI 대시보드)
│   │   ├── baseline.py            # 활성 체크포인트 station_profiles.parquet 기반 평시 기준값
│   │   ├── calendar.py            # calendar_master.parquet 기반 운행일 요일 유형·공휴일
│   │   ├── ops_status.py          # 활성 모델 지표·최근 운영 실행 매니페스트 읽기 전용 요약
│   │   ├── rate_limit.py          # 자연어 AUI·원격 MCP 클라이언트 IP별 요청 제한 (예외 IP/CIDR 지원)
│   │   ├── stations.py            # station_master.parquet 기반 역 목록
│   │   ├── schemas.py             # 요청/응답 스키마 (조회 + 자연어 AUI)
│   │   └── errors.py              # {"code", "message"} 오류 응답 처리
│   │
│   └── ops/                       # 운영 MLOps 오케스트레이션, 드리프트 모니터링 및 AI Supervisor
│       ├── __init__.py
│       ├── orchestrator.py        # 3단계 상태 머신(normal/degraded/blocked), DAG 제어, Staging 원자적 승격
│       ├── monitor.py             # 데이터 건강검진(역·시간 결측·0값 폭증) 및 실현 예측 오차 드리프트 진단
│       ├── agent.py               # Stateless Bounded Tool-Use AI Supervisor (Ollama + Allowlist 4종 + Fail-Safe)
│       ├── gpu_lock.py            # artifacts/.gpu.lock 상호 배제 락 및 Ollama keep_alive=0 VRAM 언로드
│       └── reporter.py            # Markdown·JSONL 자연어 장애 로그, GitHub Issue 및 사내 Webhook 알림 채널
│
├── web/                           # 발표·운영 공용 WebUI (빌드 없는 정적 파일, API 서버 /ui 및 GitHub Pages 제공)
│   ├── README.md                  # 실행 가이드 및 화면별 데이터 출처
│   ├── index.html                 # 운영 콘솔 · Web 대시보드 · 자연어 AUI 3탭 화면
│   └── assets/
│       ├── config.js              # API 서버 주소(apiOrigin) 런타임 설정, Pages 배포 시 교체
│       ├── app.js                 # /api/v1 조회·채팅 연동, 경로 혼잡도 계산, Canvas 차트
│       └── style.css              # 화면 스타일
│
├── skills/                        # 자연어 AUI용 프롬프트 형식 Skill
│   └── busan-metro/
│       ├── SKILL.md               # 조회 API 호출 규칙, 역명·호선·시간대 정규화, 예외 안내
│       └── references/
│           └── scenarios.md       # 대표 자연어 질의별 기대 호출·응답 검증 시나리오
│
├── tests/                         # 단위 및 통합 테스트 슈트
│
├── artifacts/                     # 모델 산출물 및 평가 결과 저장소
│   ├── baseline/
│   │   ├── checkpoints/           # 날짜·시행별 2-Tier 가중치(YYYY-MM-DD/run_NNN/) 및 active_checkpoint.json 포인터 (.gitignore 격리)
│   │   ├── checkpoints_staging/   # 날짜·시행별 gray_zone 후보 스테이징(YYYY-MM-DD/run_NNN/) 및 latest_staging.json (.gitignore 격리)
│   │   ├── runs/                  # 날짜·시행별 학습 실행 이력(YYYY-MM-DD/run_NNN/{metrics,eval_comparison,run_summary}.json) (.gitignore 격리)
│   │   ├── metrics.json           # 활성 Champion 2-Tier 모델 평가 지표 파일
│   │   └── eval_comparison.json   # 최신 Champion vs Challenger 진단 및 승격 게이트 결과 파일
│   ├── ops/                       # 운영 상태(ops_state.json), 날짜·시행별 실행 이력(runs/YYYY-MM-DD/run_NNN/) 및 AI 리포트 (.gitignore 격리)
│   └── ablation/                  # 연구 파이프라인 홀드아웃 비교 평가 산출물 (JSON·Markdown)
│       └── checkpoints/           # 연구 모델 예측 캐시 (.gitignore 격리)
│
├── data/                          # 데이터 생명주기 격리 디렉터리
│   ├── reference/                 # 룩업 테이블, 격자 위경도 매핑, 달력 마스터 참조 파일
│   ├── raw/                       # 원본 데이터 소스별 격리 (.gitignore 격리)
│   │   ├── subway/                # 원본 지하철 승하차 데이터
│   │   ├── weather/               # 원본 기상청 단기예보 데이터 및 활용가이드
│   │   ├── festival/              # 원본 축제·전시 데이터 및 활용가이드
│   │   └── calendar/              # 원본 한국천문연구원 특일 정보(공휴일) JSON 및 활용가이드
│   ├── interim/                   # 불필요 데이터 제거 및 스키마 정제 데이터 (.gitignore 격리)
│   │   ├── subway/
│   │   ├── weather/
│   │   └── festival/
│   ├── processed/                 # 유형별 전처리 완료 데이터 (.gitignore 격리)
│   ├── features/                  # 모델 학습용 최종 피처 데이터 (.gitignore 격리)
│   └── samples/                   # 로컬 개발 및 CI 검증용 미니 샘플 (subway, weather, festival, calendar, features)
│
├── docker/                        # GPU 배치 학습 컨테이너 환경
│   ├── Dockerfile                 # NVIDIA CUDA 12 + uv 환경 정의
│   └── docker-compose.yml         # GPU 자원 할당 및 볼륨 마운트 정의
│
├── docs/                          # 프로젝트 문서 및 연구 자료
│   ├── API_SPEC.md                # 사전 추론 예측 결과 조회 REST API 명세
│   └── DIRECTORY_STRUCTURE.md     # 본 문서 (디렉터리 및 모듈 명세)
│
├── scripts/                       # 데이터 수집, 마스터 빌더 및 2-Track 롤링 평가 CLI 스크립트
└── scratch/                       # 로컬 실험 및 연구용 임시 작업 디렉터리 (.gitignore 격리)
```
