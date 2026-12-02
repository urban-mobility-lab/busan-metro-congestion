# Busan-MetroFlow WebUI

빌드 없는 정적 WebUI입니다. 예측 조회 API 서버가 `/ui/`에서 함께 제공하므로 별도 웹 서버나 CORS 설정이 필요 없습니다.

## 실행

```bash
# 1. (자연어 AUI 사용 시) 로컬 Ollama에 gemma4:12b가 있어야 합니다
ollama list

# 2. API + WebUI 서버 실행
uv run uvicorn busan_metro_congestion.api.app:app --host 127.0.0.1 --port 8000
```

브라우저에서 `http://127.0.0.1:8000/`을 열면 `/ui/`로 이동합니다. 키보드 `1`·`2`·`3`으로 탭을 전환하고 `F`로 전체 화면을 켭니다.

필요한 산출물:

| 산출물 | 용도 | 없을 때 |
| --- | --- | --- |
| `artifacts/predictions/predictions.parquet` | 대시보드 예측값, AUI 조회 | 상단에 "예측 저장소 미준비", 대시보드에 오류 안내 |
| `artifacts/baseline/checkpoints/` 활성 `station_profiles.parquet` | 대시보드 회색 "평시 기준" 막대 | 평시 기준 막대·비교 문구만 숨김 |
| `artifacts/baseline/metrics.json`, 활성 `model_manifest.json` | 운영 콘솔 모델 버전·RMSE | KPI에 "-" 표시 |
| `artifacts/ops/ops_run_manifest.json`, `ops_predict_manifest.json` | 운영 콘솔 최근 실행 | "기록 없음" 표시 |
| Ollama `gemma4:12b` (`OLLAMA_BASE_URL`, `AUI_OLLAMA_MODEL`) | 자연어 AUI | 채팅에 `LLM_UNAVAILABLE` 안내 |

## 화면별 데이터 출처

### 1. 자율형 MLOps 콘솔

- KPI 카드(최근 동기화, 운영 모델 버전, 검증 RMSE)는 `GET /api/v1/ops/status`의 실제 운영 산출물 값입니다. 다음 예정 동기화는 GitHub Actions 정기 스케줄(수집·학습 매일 01:00, 배치 추론 매일 05:00 KST) 기준입니다.
- **[파이프라인 수동 실행]은 시연용 시뮬레이션입니다.** 실제 수집·학습·배치 추론을 구동하지 않으며, 끝난 뒤에도 운영 모델·예측 저장소·KPI는 바뀌지 않습니다. 실제 실행은 `scripts/run_ops_pipeline.py`와 정기 워크플로가 담당합니다.

### 2. Web 대시보드

- 날짜를 고를 때마다 `GET /api/v1/predictions/network?date=`로 그날 전 역 24시간 예측을 한 번에 받아 캐시합니다.
- 날짜 목록은 `GET /api/v1/calendar`와 `model-info`의 예측 가능 기간으로 만들며, 오늘(KST)부터 14일과 그 이후 가까운 공휴일 2일을 보여 줍니다.
- 혼잡 등급(여유·보통·주의·혼잡)은 저장소 전체 운행 시간대(05~24시) 예측값의 p50·p78·p92 분위수로 나눈 **상대 등급**입니다. 혼잡률(%)이 아닙니다.
- 회색 막대 "평시 기준"은 활성 모델의 학습 기간 (역 × 요일 유형 × 시간대) 평균입니다.
- 10분 단위 값은 정시 예측값을 단조 3차 보간(PCHIP)한 값이며 정시에서는 예측값과 같습니다.
- 경로 혼잡도의 역간 소요시간은 역 좌표 직선거리로 추정(구간 2~4분, 환승 4분)한 값이며 실제 열차 시각표가 아닙니다.

### 3. 자연어 AUI

- 질문은 `POST /api/v1/chat`으로 보내며, 서버가 `skills/busan-metro/SKILL.md`와 현재 KST 달력·`model-info`를 주입해 로컬 Ollama 모델을 호출합니다.
- 오른쪽 트레이스는 응답의 `tool_calls`(실제로 실행된 읽기 전용 도구 호출)를 그대로 표시합니다.
- [새 대화]는 `DELETE /api/v1/chat/{session_id}`로 서버 세션 이력을 지웁니다.
- 예시 질문은 Skill 검증 시나리오(`skills/busan-metro/references/scenarios.md`)에서 골랐습니다. 경로·출발 시각 추천처럼 Skill 도구 범위 밖의 질문은 대시보드에서 확인합니다.
