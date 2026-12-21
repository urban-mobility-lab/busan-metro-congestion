# 사전 추론 혼잡도 예측 결과 조회 API 명세서 (API_SPEC.md)

> 관련 이슈: #27 `[feat] 사전 추론 혼잡도 예측 결과 조회 API 구현`
>
> 배치 추론 파이프라인(`busan_metro_congestion/modeling/predict.py`)이 사전 적재한 예측 결과 저장소를 조회해 노선·역사·날짜·시간대별 예측 승객 수를 반환하는 경량 REST API의 명세입니다. WebUI와 자연어 AUI 프롬프트 Skill이 공통으로 호출하는 표준 응답 스키마를 정의합니다.

---

## 1. 개요

| 항목 | 내용 |
| --- | --- |
| 프레임워크 | FastAPI (OpenAPI 3 자동 생성) |
| 패키지 위치 | `busan_metro_congestion/api/` |
| Base Path | `/api/v1` |
| 실행 | `uv run uvicorn busan_metro_congestion.api.app:app` |
| 대화형 문서 | `GET /docs` (Swagger UI), `GET /openapi.json` |
| 인증 | `/api/v1`은 없음 (조회 전용 공개 API). 원격 MCP `/mcp`만 Bearer 토큰 필수 (6장) |
| 지원 메서드 | 조회 엔드포인트 `GET` 전용, 자연어 질의응답 `POST /api/v1/chat`, 세션 초기화 `DELETE /api/v1/chat/{session_id}` |
| 자연어 응답 모델 | 로컬 Ollama(기본) 또는 Gemini API. 질문마다 `backend`로 선택 (4.8절) |
| WebUI | `GET /`는 `/ui/`로 이동, `/ui/`에서 `web/` 정적 파일 제공 (`web/README.md`) |
| CORS | `BUSAN_METRO_CORS_ORIGINS`(기본 `https://urban-mobility-lab.github.io`) 출처의 `GET`·`POST`·`DELETE` 허용 (GitHub Pages 배포 화면용) |
| 문자 인코딩 | `application/json; charset=utf-8` |
| 시간대 | 모든 날짜·시각은 KST(UTC+09:00) 기준 |

### 1.1 모듈 구성

| 파일 | 역할 |
| --- | --- |
| `api/app.py` | `create_app()` 앱 팩토리, `/api/v1` 라우트 정의, WebUI(`/ui`) 정적 제공 |
| `api/aui.py` | `skills/busan-metro/SKILL.md` 기반 자연어 AUI 서비스 (Ollama Stateless `/api/chat`, 세션 격리, 도구 실행부 `ToolExecutor` 주입, 질문별 백엔드 선택) |
| `api/llm_gemini.py` | Gemini API(`generateContent` REST) 백엔드. Ollama 형식 대화·도구 ↔ Gemini 형식 변환, `GEMINI_API_KEY` 로더 |
| `api/tools.py` | AUI·MCP 공용 읽기 전용 조회 도구 레지스트리 (도구 이름·JSON Schema·실행 함수, 허용 목록) |
| `api/prompting.py` | AUI·MCP 공용 런타임 프롬프트 (현재 KST 시각, 가까운 날짜 달력표, `model-info`, 도구 규칙) |
| `api/mcp_server.py` | 같은 도구 레지스트리를 MCP로 노출하는 서버 (stdio `busan-metro-mcp`, `/mcp` Streamable HTTP, 6장) |
| `api/interpolation.py` | 시간대 예측값의 분 단위 보간 (구간 중앙 기준 PCHIP, WebUI `evalPchipAtMins`와 같은 규칙) |
| `api/predictions.py` | 예측 결과 저장소(Parquet) 로드·스키마 검증·조회, 혼잡 등급 경계 산출 |
| `api/network.py` | 운행일 하루 전 역 시간대 예측 일괄 조회 |
| `api/baseline.py` | 활성 체크포인트 `station_profiles.parquet` 기반 평시 기준값 |
| `api/calendar.py` | `data/reference/calendar_master.parquet` 기반 요일 유형·공휴일 |
| `api/ops_status.py` | 활성 모델 지표·최근 운영 실행 매니페스트 읽기 전용 요약 |
| `api/stations.py` | `data/reference/station_master.parquet` 기반 역 목록 |
| `api/schemas.py` | 요청/응답 Pydantic 스키마 |
| `api/errors.py` | `{"code", "message"}` 형식 오류 응답 통일 |

`create_app()`은 저장소 경로와 역 마스터 경로를 인자로 받아, 테스트에서 `data/samples/predictions/predictions_sample.parquet`를 주입해 오프라인으로 검증합니다.

---

## 2. 데이터 소스 계약

### 2.1 예측 결과 저장소

| 항목 | 내용 |
| --- | --- |
| 운영 경로 | `artifacts/predictions/predictions.parquet` (`modeling.predict.DEFAULT_PREDICTIONS_PATH`) |
| 테스트 샘플 | `data/samples/predictions/predictions_sample.parquet` (4개 역 × 2일 × 24시간 = 192행) |
| 생성 주체 | `run_batch_inference()` — 임시 파일 + `os.replace()` 원자적 교체 |
| 복합 키 | `(station_id, target_date, target_hour)` 유일 |

API는 배치 추론 산출물 스키마 계약 `PREDICTION_SCHEMA`(9컬럼)를 그대로 따르며, 로드 시 `modeling.predict.validate_predictions_df()`로 정합성을 검증합니다.

| 컬럼 | Polars 타입 | 설명 | 응답 필드 |
| --- | --- | --- | --- |
| `station_id` | `Int64` | 역 번호 | `station_id` |
| `station_name` | `String` | 역 이름 | `station_name` |
| `line_num` | `Int8` | 호선 (1~4) | `line_num` |
| `target_date` | `Date` | 예측 대상 운행일 | `date` |
| `target_hour` | `Int8` | 시간대 (1~24) | `predictions[].hour` |
| `target_datetime` | `Datetime("us")` | 시간대 물리 시각 (24시 → 익일 00:00) | `predictions[].target_datetime` |
| `predicted_passengers` | `Float32` | 예측 승객 수 (≥ 0, 유한값) | `predictions[].predicted_passengers` |
| `model_version` | `String` | 모델 버전 | `model_version` |
| `generated_at` | `Datetime("us")` | 배치 생성 시각 (naive UTC) | `generated_at` (KST 변환) |

### 2.2 시간대 규약

- `hour`(= `target_hour`)는 1~24 정수입니다. `8`은 08:00~09:00 구간, `24`는 다음 날 00:00~01:00 구간입니다.
- `24`시는 `date`의 운행일에 속하며, `target_datetime`은 익일 `00:00:00`입니다.
- `generated_at`은 저장소에 naive UTC로 기록되어 있으며, API는 `+09:00` 오프셋이 붙은 KST ISO 8601 문자열로 변환해 반환합니다.

### 2.2.1 예측 거리와 먼 날짜 안내

- `lead_days` = 운행일(`date`) − 배치 생성일(`generated_at`의 KST 날짜), 일 단위입니다. 저장소 컬럼을 추가하지 않고 API가 응답마다 계산합니다.
- `far_date_notice`는 `lead_days`가 안내 기준 일수 이상이면 `true`입니다. 먼 날짜 예측은 가까운 날짜보다 정확도가 낮을 수 있으므로 화면·자연어 답변이 이를 안내합니다.
- 안내 기준 일수는 환경 변수 `BUSAN_METRO_FAR_DATE_NOTICE_DAYS`(0 이상 정수, 기본 14) 또는 `create_app(far_date_notice_days=...)`로 정합니다. 정수가 아니거나 음수면 서버 시작 시 실패합니다.
- 예측 가능 기간의 길이는 고정값이 아니며 항상 `/model-info`의 `available_from`~`available_to`를 따릅니다.

### 2.3 역 마스터

- `data/reference/station_master.parquet` (1~4호선 114개 역)에서 `station_id`, `station_name`, `line_num`, `lat`, `lng`를 읽습니다.
- 역 존재 여부(`STATION_NOT_FOUND`)는 역 마스터 기준으로 판정합니다.

### 2.4 로드 및 갱신

- 저장소는 첫 요청 시 로드하고 메모리에 보관합니다.
- 요청마다 파일의 수정 시각(mtime)을 확인해, 배치 추론이 파일을 교체하면 다음 요청에서 다시 로드합니다.
- 파일 부재, 0행, 스키마 검증 실패 시 해당 요청은 `503 PREDICTION_NOT_READY`로 응답하며 실패 상태를 캐시하지 않습니다.

---

## 3. 공통 규칙

### 3.1 오류 응답 형식

모든 오류는 아래 형식으로 통일합니다.

```json
{
  "code": "STATION_NOT_FOUND",
  "message": "역 번호 999을(를) 찾을 수 없습니다."
}
```

| 필드 | 타입 | 설명 |
| --- | --- | --- |
| `code` | string | 기계 판독용 오류 코드 |
| `message` | string | 사용자에게 그대로 보여줄 수 있는 한국어 메시지 |

### 3.2 오류 코드

| HTTP | `code` | 발생 조건 |
| --- | --- | --- |
| 404 | `STATION_NOT_FOUND` | 역 마스터에 없는 `station_id` |
| 404 | `INVALID_REQUEST` | 정의되지 않은 경로 |
| 405 | `INVALID_REQUEST` | `GET` 이외 메서드 |
| 422 | `INVALID_REQUEST` | 필수 파라미터 누락, 타입·형식 오류 (예: `date=2026-13-01`) |
| 422 | `INVALID_HOUR` | `hour`가 1~24 범위 밖 |
| 422 | `INVALID_LINE` | `line_num`이 1~4 범위 밖 |
| 422 | `INVALID_TIME` | `/predictions/minutely`의 `time`이 `HH:MM` 형식이 아니거나 05:00~24:00 밖, `step_minutes`가 5·10·15·30이 아님 |
| 422 | `DATE_OUT_OF_RANGE` | 저장소에 해당 역·날짜의 예측이 없음 (예측 가능 기간 밖) |
| 422 | `INVALID_DATE_RANGE` | `/calendar`의 `date_to`가 `date_from`보다 앞서거나 기간이 92일 초과 |
| 503 | `PREDICTION_NOT_READY` | 저장소 파일 부재·빈 저장소·스키마 계약 위반, 처리 중 예기치 못한 오류 |
| 429 | `RATE_LIMITED` | `POST /chat` 클라이언트 IP별 분당 허용 횟수(`AUI_RATE_LIMIT_PER_MINUTE`, 기본 6) 초과. `Retry-After` 헤더 포함, `AUI_RATE_LIMIT_EXEMPT` IP/CIDR은 제외 |
| 429 | `RATE_LIMITED` | `POST /chat`의 Gemini 백엔드 전체 호출 상한(`AUI_GEMINI_RATE_LIMIT_PER_MINUTE`, `AUI_GEMINI_DAILY_LIMIT`) 초과. `Retry-After` 헤더 포함 |
| 422 | `BACKEND_UNAVAILABLE` | `POST /chat`의 `backend`가 서버에 설정되지 않음 (예: `GEMINI_API_KEY` 없음) |
| 503 | `MODEL_UPDATING` | GPU 모델 정기 학습 락(`.gpu.lock`) 활성화 중 로컬 GPU 백엔드(Ollama) 자연어 질의 수신 |
| 503 | `LLM_UNAVAILABLE` | Ollama 또는 Gemini API 연결 실패·타임아웃·5xx 오류, Gemini 요청 거절 |

검증 순서는 `파라미터 형식 → hour/line_num 범위 → 역 존재 → 저장소 준비 → 날짜 범위`입니다.

---

## 4. 엔드포인트

| 메서드 | 경로 | 설명 |
| --- | --- | --- |
| GET | `/api/v1/health` | 서버 생존 확인 |
| GET | `/api/v1/stations` | 역 목록 (노선 필터) |
| GET | `/api/v1/model-info` | 저장소 메타데이터 (모델 버전, 예측 가능 기간) |
| GET | `/api/v1/predictions` | 역·날짜·시간대별 예측 승객 수 |
| GET | `/api/v1/predictions/network` | 운행일 하루 전 역 시간대별 예측 + 평시 기준 + 혼잡 등급 경계 (WebUI) |
| GET | `/api/v1/calendar` | 운행일 요일 유형·공휴일 (WebUI 날짜 선택) |
| GET | `/api/v1/ops/status` | 활성 모델 지표·최근 운영 실행 요약 (WebUI 운영 콘솔) |
| POST | `/api/v1/chat` | 자연어 질의응답 (로컬 LLM 또는 Gemini + 읽기 전용 예측 도구) |
| GET | `/api/v1/chat/backends` | 선택할 수 있는 자연어 응답 백엔드와 기본값 |
| DELETE | `/api/v1/chat/{session_id}` | 자연어 대화 세션 이력 초기화 |
| POST·GET·DELETE | `/mcp` | MCP Streamable HTTP (`BUSAN_METRO_MCP_TOKEN` 설정 시에만 열림, 6장) |

### 4.1 `GET /api/v1/health`

서버 프로세스 생존 여부만 확인하며 저장소 상태와 무관하게 `200`을 반환합니다. 저장소 준비 여부는 `/model-info`로 확인합니다.

**응답 200**

```json
{ "status": "ok" }
```

### 4.2 `GET /api/v1/stations`

역 마스터의 역 목록을 `station_id` 오름차순으로 반환합니다.

**Query Parameters**

| 이름 | 타입 | 필수 | 설명 |
| --- | --- | --- | --- |
| `line_num` | integer (1~4) | N | 지정 시 해당 호선 역만 반환 |

**응답 200** — `Station[]`

```json
[
  {
    "station_id": 119,
    "station_name": "서면",
    "line_num": 1,
    "lat": 35.158282,
    "lng": 129.059556
  }
]
```

| 필드 | 타입 | 설명 |
| --- | --- | --- |
| `station_id` | integer | 역 번호 |
| `station_name` | string | 역 이름 |
| `line_num` | integer | 호선 번호 (1~4) |
| `lat` | number | 위도 (WGS84) |
| `lng` | number | 경도 (WGS84) |

**오류**: `422 INVALID_LINE`, `422 INVALID_REQUEST`

### 4.3 `GET /api/v1/model-info`

현재 적재된 예측 결과 저장소의 메타데이터를 반환합니다. 클라이언트는 `available_from`~`available_to`로 날짜 선택 범위를 제한합니다.

**응답 200**

```json
{
  "model_version": "0.1.0-set1-sample",
  "generated_at": "2026-11-25T19:00:00+09:00",
  "available_from": "2026-12-01",
  "available_to": "2026-12-05",
  "station_count": 4,
  "row_count": 192
}
```

| 필드 | 타입 | 설명 |
| --- | --- | --- |
| `model_version` | string | 저장소의 `model_version` |
| `generated_at` | string (date-time, KST) | 저장소의 `generated_at` 최댓값 |
| `available_from` | string (date) | `target_date` 최솟값 |
| `available_to` | string (date) | `target_date` 최댓값 |
| `station_count` | integer | 저장소에 포함된 고유 역 수 |
| `row_count` | integer | 저장소 전체 행 수 |

`available_from`~`available_to`는 저장소의 최소·최대 날짜이며, 그 사이 날짜가 모두 존재함을 보장하지는 않습니다. 개별 날짜의 존재 여부는 `/predictions` 응답으로 판정합니다.

**오류**: `503 PREDICTION_NOT_READY`

### 4.4 `GET /api/v1/predictions`

한 역의 하루 동안 시간대별 예측 승객 수를 반환합니다.

**Query Parameters**

| 이름 | 타입 | 필수 | 설명 |
| --- | --- | --- | --- |
| `station_id` | integer | Y | 역 번호 |
| `date` | string (`YYYY-MM-DD`) | Y | 조회 운행일 (KST) |
| `hour` | integer (1~24), 반복 가능 | N | 조회 시간대. 생략 시 1~24 전체. 중복은 제거하고 오름차순 정렬 |

**요청 예시**

```http
GET /api/v1/predictions?station_id=119&date=2026-12-01&hour=8&hour=24
```

**응답 200** — `PredictionResponse`

```json
{
  "station_id": 119,
  "station_name": "서면",
  "line_num": 1,
  "lat": 35.158282,
  "lng": 129.059556,
  "date": "2026-12-01",
  "model_version": "0.1.0-set1-sample",
  "generated_at": "2026-11-25T19:00:00+09:00",
  "lead_days": 6,
  "far_date_notice": false,
  "predictions": [
    {
      "hour": 8,
      "target_datetime": "2026-12-01T08:00:00+09:00",
      "predicted_passengers": 4195.6
    },
    {
      "hour": 24,
      "target_datetime": "2026-12-02T00:00:00+09:00",
      "predicted_passengers": 168.0
    }
  ]
}
```

| 필드 | 타입 | 설명 |
| --- | --- | --- |
| `station_id` ~ `lng` | — | `Station`과 동일 (역 마스터 기준) |
| `date` | string (date) | 조회 운행일 |
| `model_version` | string | 해당 행들의 `model_version` |
| `generated_at` | string (date-time, KST) | 해당 행들의 배치 생성 시각 |
| `lead_days` | integer | 예측 거리 (2.2.1) |
| `far_date_notice` | boolean | 먼 날짜 안내 여부 (2.2.1) |
| `predictions` | `HourlyPrediction[]` | 요청 시간대 순서의 예측 목록 |

`HourlyPrediction`

| 필드 | 타입 | 설명 |
| --- | --- | --- |
| `hour` | integer (1~24) | 시간대 |
| `target_datetime` | string (date-time, KST) | 시간대 시작 시각 (24시는 익일 00:00) |
| `predicted_passengers` | number | 예측 승객 수 (≥ 0, 소수 첫째 자리 반올림) |

**처리 규칙**

- 저장소에 `(station_id, date)` 행이 하나도 없으면 `422 DATE_OUT_OF_RANGE`를 반환합니다.
- 요청한 시간대 중 일부가 저장소에 없으면 부분 응답하지 않고 `503 PREDICTION_NOT_READY`를 반환합니다. 정상 산출물은 역·날짜마다 24개 시간대를 모두 포함합니다.

**오류**

| 상황 | 응답 |
| --- | --- |
| `station_id` 또는 `date` 누락 | `422 INVALID_REQUEST` — `"요청 값이 올바르지 않습니다. date 값이 필요합니다."` |
| `date=2026-12-32` | `422 INVALID_REQUEST` — `"요청 값이 올바르지 않습니다. date 값의 형식이 올바르지 않습니다."` |
| `hour=0` | `422 INVALID_HOUR` — `"hour는 1부터 24 사이여야 합니다. 받은 값: [0]"` |
| `station_id=999` | `404 STATION_NOT_FOUND` — `"역 번호 999을(를) 찾을 수 없습니다."` |
| `date=2027-01-01` | `422 DATE_OUT_OF_RANGE` — `"2027-01-01은(는) 예측 가능 기간(2026-12-01 ~ 2026-12-05)을 벗어났습니다."` |
| 저장소 부재·빈 저장소 | `503 PREDICTION_NOT_READY` — `"예측 모델이 준비되지 않았습니다. 잠시 후 다시 시도해 주세요."` |

### 4.4.1 `GET /api/v1/predictions/minutely`

한 역·한 운행일의 시간대 예측을 분 단위로 보간해 반환합니다. 자연어 AUI의 `get_predictions_by_minute` 도구와 같은 조회 로직(`tools.query_minute_predictions`)을 씁니다.

| 파라미터 | 형식 | 설명 |
| --- | --- | --- |
| `station_id` | int, 필수 | 역 번호 |
| `date` | `YYYY-MM-DD`, 필수 | 조회 운행일 (KST) |
| `time` | `HH:MM`, 반복 가능 | 특정 시각 (05:00~24:00). 중복 제거 후 오름차순. 있으면 `step_minutes`는 쓰지 않음 |
| `step_minutes` | int | `time`이 없을 때 슬롯 간격: 5, 10, 15, 30 (기본 10). 05:00부터 24:00까지 |

**보간 규칙** (`api/interpolation.py`, WebUI와 동일)

- 시간대 h의 예측값(h시~h+1시 합계)을 구간 중앙 **h:30**에 두고 Fritsch–Carlson 단조 3차 Hermite(PCHIP)로 잇습니다. 매시 30분 값은 그 시간대 예측값(정수 반올림)과 같고, 그 밖의 시각은 인접한 두 시간대 값 사이에 있습니다.
- 값은 **그 시각 무렵의 시간당 환산 인원**(`basis: "hourly_rate"`)이며 "그 몇 분 동안의 인원"이 아닙니다. 분 단위 값을 더해 합계를 만들지 않습니다.
- 입력은 0 이상 정수로 반올림(JavaScript `Math.round`와 동일)한 뒤 보간하고 결과도 정수입니다. 05:00~05:29는 4·5시간대 사이, 23:30 이후(24:00 포함)는 23·24시간대 사이 값입니다.
- 혼잡 등급은 포함하지 않습니다.

**응답 200** — `MinutePredictionResponse`

```json
{
  "station_id": 119,
  "station_name": "서면",
  "line_num": 1,
  "lat": 35.158282,
  "lng": 129.059556,
  "date": "2026-12-01",
  "model_version": "0.1.0-set1-sample",
  "generated_at": "2026-11-25T19:00:00+09:00",
  "lead_days": 6,
  "far_date_notice": false,
  "method": "pchip",
  "anchor": "hour_center",
  "basis": "hourly_rate",
  "step_minutes": null,
  "slots": [
    {"time": "08:10", "target_datetime": "2026-12-01T08:10:00+09:00", "value": 3992, "is_interpolated": true, "source_hours": [7, 8]},
    {"time": "08:30", "target_datetime": "2026-12-01T08:30:00+09:00", "value": 4196, "is_interpolated": false, "source_hours": [8]}
  ],
  "summary": {"count": 2, "peak_slot": {"time": "08:30", "value": 4196}, "quiet_top3_slots_06_22": null}
}
```

| 필드 | 설명 |
| --- | --- |
| `slots[].time` | `HH:MM`. `24:00`의 `target_datetime`은 익일 00:00 |
| `slots[].is_interpolated` | 매시 30분이면 `false` (시간대 예측값과 동일) |
| `slots[].source_hours` | 보간에 쓰인 시간대 (1~24) |
| `summary.peak_slot` | 값이 가장 큰 슬롯 (같으면 이른 시각) |
| `summary.quiet_top3_slots_06_22` | 06:00~21:59 슬롯 중 값이 작은 3개. 간격 조회일 때만 제공, `time` 조회면 `null` |

**오류**: `404 STATION_NOT_FOUND`, `422 INVALID_TIME`, `422 INVALID_REQUEST`, `422 DATE_OUT_OF_RANGE`, `503 PREDICTION_NOT_READY`

### 4.5 `GET /api/v1/predictions/network`

한 운행일의 저장소 전 역 시간대 1~24 예측을 한 번에 반환합니다. WebUI 대시보드가 역사별 조회와 경로 혼잡도 계산에 사용합니다.

**Query Parameters**: `date` (string `YYYY-MM-DD`, 필수)

**응답 200** — `NetworkPredictionResponse`

```json
{
  "date": "2026-12-25",
  "weekday": 5,
  "is_weekend": false,
  "is_holiday": true,
  "day_type": "sunday_holiday",
  "model_version": "0.2.0-gapsafe77-20261201T075143Z",
  "generated_at": "2026-12-01T16:54:34+09:00",
  "lead_days": 24,
  "far_date_notice": true,
  "congestion_thresholds": {"moderate": 507.2, "caution": 1105.1, "crowded": 2048.1},
  "stations": [
    {
      "station_id": 95,
      "station_name": "다대포해수욕장",
      "line_num": 1,
      "predicted_passengers": [3.3, 1.6, "… 24개"],
      "baseline_passengers": [8.3, 8.0, "… 24개"]
    }
  ]
}
```

| 필드 | 설명 |
| --- | --- |
| `weekday`, `is_weekend`, `is_holiday`, `day_type` | `CalendarDay`와 동일 (4.6 참고) |
| `lead_days`, `far_date_notice` | 예측 거리와 먼 날짜 안내 여부 (2.2.1) |
| `congestion_thresholds` | 저장소 전체 운행 시간대(05~24시) 예측값 p50·p78·p92. WebUI의 여유/보통/주의/혼잡 **상대 등급** 경계이며 혼잡률이 아닙니다 |
| `stations[].predicted_passengers` | 시간대 1~24 예측 승객 수 (index 0 = 01~02시, 23 = 익일 00~01시, 소수 첫째 자리) |
| `stations[].baseline_passengers` | 활성 체크포인트 `station_profiles.parquet`의 같은 `day_type` 학습 기간 평균. 프로파일 부재·손상·해당 역 누락 시 `null` |

**처리 규칙**: 해당 날짜 행이 없으면 `422 DATE_OUT_OF_RANGE`, 어떤 역이든 24개 시간대가 모두 있지 않으면 `503 PREDICTION_NOT_READY`입니다. 기준값 프로파일 문제는 오류로 만들지 않습니다.

### 4.6 `GET /api/v1/calendar`

`data/reference/calendar_master.parquet`의 운행일 정보를 반환합니다. 달력 마스터 범위 밖 날짜는 생략합니다.

**Query Parameters**: `date_from`, `date_to` (string `YYYY-MM-DD`, 필수, 양 끝 포함, 최대 92일)

**응답 200** — `CalendarDay[]`

```json
[{"date": "2026-12-25", "weekday": 5, "is_weekend": false, "is_holiday": true, "day_type": "sunday_holiday"}]
```

| 필드 | 설명 |
| --- | --- |
| `weekday` | ISO 요일 번호 (월=1 … 일=7) |
| `is_holiday` | 법정 공휴일·대체공휴일 여부 (`/predictions/network`에서 달력 마스터 범위 밖이면 `null`) |
| `day_type` | `weekday`(평일) / `saturday`(토) / `sunday_holiday`(일·공휴일). 학습 프로파일과 같은 `gap_safe.add_day_type()` 규칙 |

**오류**: `422 INVALID_DATE_RANGE`, `422 INVALID_REQUEST`

### 4.7 `GET /api/v1/ops/status`

운영 산출물을 읽어 WebUI 운영 콘솔 KPI를 반환합니다. 파일이 없거나 손상된 항목은 `null` 또는 생략하며 오류로 만들지 않습니다.

| 필드 | 출처 |
| --- | --- |
| `model.model_version`, `feature_set`, `primary_tier`, `trained_at`, `train_date_from/to` | 활성 체크포인트 `model_manifest.json` (없으면 `metrics.json`) |
| `model.metrics` | `artifacts/baseline/metrics.json`의 주 Tier `ensemble`(Random Forest + LightGBM 결합) (`rmse`, `mae`, `wape`, `peak_mae`, `r2`, `pearson_r`) |
| `model.promotion_decision` | `metrics.json`의 `promotion_gate.decision` |
| `training_in_progress` | GPU 학습 락(`.gpu.lock`) 존재 여부 |
| `last_runs[]` | `artifacts/ops/ops_run_manifest.json`(sync_and_train), `ops_predict_manifest.json`(batch_predict)의 `workflow`, `status`, `ops_state`, `action`, `promoted`, `executed_at`, `agent.summary` |

### 4.8 `POST /api/v1/chat`

`skills/busan-metro/SKILL.md` 규칙과 `api/tools.py` 레지스트리의 읽기 전용 도구를 연결해 로컬 LLM(Ollama) 또는 Gemini API 기반 자연어 질의응답을 수행합니다. 도구는 두 백엔드 모두 서버 프로세스 안에서 실행합니다.

| 도구 | 대응 REST | 용도 |
| --- | --- | --- |
| `get_model_info` | `GET /model-info` | 모델 버전·예측 가능 기간 재확인 |
| `search_stations` | — | 역 이름·별칭·부분 일치 검색 (`SKILL.md` 3장 규칙) |
| `list_stations` | `GET /stations` | 호선별 역 목록 |
| `get_predictions` | `GET /predictions` | 시간대별 예측 + 결정론적 `summary` |
| `get_predictions_by_minute` | `GET /predictions/minutely` | 분 단위 보간값 (`times` 배열 또는 `step_minutes`) + `peak_slot`·`quiet_top3_slots_06_22` |
| `get_calendar` | `GET /calendar` | 날짜 범위의 요일·공휴일 + `weekday_ko`, `days_from_today`, `in_prediction_range` (달력 마스터 밖 날짜도 `is_holiday: null`로 포함) |

- 매 요청마다 `SKILL.md`, 현재 KST 시각, 가까운 날짜 해석용 달력 표(오늘부터 14일), 현재 `model-info`를 시스템 프롬프트에 주입하고 Ollama Stateless `/api/chat`만 호출합니다. 달력 표는 예측 가능 기간이 아니며, 표 밖 날짜는 `get_calendar`로 해석합니다.
- `get_predictions` 도구 응답에는 다항 합산 오차 방지를 위한 결정론적 `summary`(`selected_sum_rounded`, `daily_sum_05_24_rounded`, `quiet_top3_06_21`, `peak_hour_05_24`)가 포함됩니다.
- '8시 10분'처럼 1시간보다 짧은 단위 질문은 `get_predictions_by_minute`를 쓰고, 값을 'HH:MM 무렵 시간당 약 N명(시간대 예측을 보간한 값)'으로 말하도록 프롬프트에서 지시합니다.
- 예측 응답의 `far_date_notice`가 `true`면 답변에 정확도 안내를 한 줄 덧붙이도록 프롬프트에서 지시합니다.
- 허용 목록 외 도구 호출은 `403 TOOL_NOT_ALLOWED`로 차단하며, GPU 학습 락(`.gpu.lock`) 활성화 중에는 Ollama를 호출하지 않고 `503 MODEL_UPDATING`을 반환합니다. Gemini 백엔드는 로컬 GPU를 쓰지 않으므로 갱신 중에도 응답합니다.

**백엔드 선택**

| `backend` | 모델 | 설정 | 비고 |
| --- | --- | --- | --- |
| `ollama` | `AUI_OLLAMA_MODEL` (기본 `gemma4:12b`) | `OLLAMA_BASE_URL` | 로컬 GPU, 질문이 외부로 나가지 않음 |
| `gemini` | `AUI_GEMINI_MODEL` (기본 `gemini-3.8-flash`) | `GEMINI_API_KEY` (환경 변수 또는 `.env`) | 질문·도구 결과가 Google로 전송됨 |

- 요청에서 `backend`를 생략하면 `AUI_LLM_BACKEND`(기본 `ollama`)를 씁니다. 기본값으로 지정한 백엔드를 쓸 수 없으면(예: `gemini`인데 키 없음) 서버 시작이 실패합니다.
- Gemini는 `generateContent` REST API를 `requests`로 직접 호출하고(새 의존성 없음), 함수 호출 다음 요청에 모델 응답 부분(`thoughtSignature` 포함)을 그대로 돌려보냅니다. 일시 오류(429·5xx·연결 실패)는 1회 재시도합니다. 키는 요청 헤더로만 보내며 응답·로그에 남기지 않습니다.
- Gemini 호출 상한은 서버 전체 합산이며 질문 1회를 1회로 셉니다: 분당 `AUI_GEMINI_RATE_LIMIT_PER_MINUTE`(기본 10), 하루(24시간 이동 구간) `AUI_GEMINI_DAILY_LIMIT`(기본 200). `0`이면 제한하지 않습니다. 클라이언트 IP별 제한(`AUI_RATE_LIMIT_PER_MINUTE`)도 함께 적용합니다.
- 비용과 데이터 사용 조건은 키를 만든 Google 프로젝트의 등급·결제 설정을 따릅니다. 무료 등급에서는 입력이 Google 제품 개선에 쓰일 수 있으므로, 결제(Google Developer 크레딧 포함)가 연결된 유료 등급 프로젝트의 키를 씁니다.

**Request Body** — `ChatRequest`

```json
{
  "message": "내일 서면역 1호선 출근 시간 이용객 알려 줘",
  "session_id": "optional-session-id",
  "backend": "ollama"
}
```

**응답 200** — `ChatResponse`

```json
{
  "session_id": "7f3c9f...",
  "answer": "내일(12/1 화) 서면역 1호선 출근 시간(07~09시) 예측은 약 7,201명입니다...",
  "model": "gemma4:12b",
  "backend": "ollama",
  "elapsed_ms": 5420,
  "tool_calls": [
    {"tool": "search_stations", "arguments": {"query": "서면역", "line_num": 1}, "status_code": 200},
    {"tool": "get_predictions", "arguments": {"station_id": 119, "date": "2026-12-01", "hour": [7, 8]}, "status_code": 200}
  ]
}
```

**오류**: `422 INVALID_REQUEST` (빈 질문/형식 오류, 알 수 없는 `backend`), `422 BACKEND_UNAVAILABLE` (설정되지 않은 백엔드), `429 RATE_LIMITED` (IP별 분당 횟수 또는 Gemini 호출 상한 초과, LLM 미호출), `503 MODEL_UPDATING` (정기 학습 중 Ollama 선택), `503 LLM_UNAVAILABLE` (Ollama·Gemini 연결 실패·타임아웃·거절)

### 4.8.1 `GET /api/v1/chat/backends`

WebUI 모델 선택 목록용입니다. 설정되지 않은 백엔드도 `available: false`로 포함합니다.

```json
{
  "default": "ollama",
  "backends": [
    {"id": "ollama", "label": "로컬 Gemma (Ollama)", "model": "gemma4:12b", "available": true, "uses_local_gpu": true, "sends_to_external": false},
    {"id": "gemini", "label": "Gemini", "model": "gemini-3.8-flash", "available": true, "uses_local_gpu": false, "sends_to_external": true}
  ]
}
```

### 4.9 `DELETE /api/v1/chat/{session_id}`

지정한 `session_id`의 멀티턴 대화 이력을 즉시 삭제합니다.

**응답 200** — `SessionClearResponse`

```json
{
  "session_id": "7f3c9f...",
  "cleared": true
}
```

---

## 5. 테스트 범위 (`tests/test_api.py`, `tests/test_aui_chat.py`, `tests/test_webui_api.py`, `tests/test_mcp_server.py`)

모든 테스트는 `data/samples/predictions/predictions_sample.parquet`와 `data/reference/station_master.parquet`만 사용하며 FastAPI `TestClient`로 오프라인 실행합니다.

| 분류 | 케이스 |
| --- | --- |
| 정상 조회 | `/health`, `/stations` 전체·`line_num` 필터, `/model-info` 메타데이터, `/predictions` 전체 24시간·`hour` 부분 조회·중복 `hour` 정렬 |
| 스키마 정합성 | 응답 필드가 `PREDICTION_SCHEMA`와 1:1 대응, 24시 `target_datetime` 익일 00:00, `generated_at` KST 변환 |
| 경계 조건 | 미존재 역(`404`), 저장소 기간 밖 날짜(`422`), `hour` 0·25(`422`), `line_num` 5(`422`), 필수 파라미터 누락·형식 오류(`422`) |
| 실패 경로 | 저장소 파일 부재·0행·컬럼 불일치(`503`), 실패 후 파일 생성 시 정상 복구, 파일 교체 시 재로드 |
| 공통 | 미정의 경로 `404`, `POST` `405`, 모든 오류 본문이 `{"code", "message"}` |
| 장기 예측 대응 (`tests/test_aui_long_horizon.py`) | `get_calendar`와 `/calendar` 일치, 달력 마스터 밖 날짜, 92일·역순 범위 거부, 저장소 미준비 시 기간 정보 `null`, `lead_days`·`far_date_notice` 경계(세 엔드포인트 공통), 기준 일수 환경 변수 검증 |
| 분 단위 보간 (`tests/test_minute_predictions.py`) | WebUI `evalPchipAtMins` 실행값과 일치(자정 넘김 포함), 매시 30분 = 시간대 예측값, 단조 범위, 24:00 익일 처리, `peak_slot`·한산 3개, 시각·간격 오류(`INVALID_TIME`), 도구 응답 = REST 응답, 채팅 경유 호출과 시간당 환산 규칙 |
| MCP 서버 (`tests/test_mcp_server.py`) | SDK in-memory 세션: `tools/list` 이름·설명·스키마 = 레지스트리, 도구 6종 `tools/call` 결과 = `ToolRegistry.execute` 본문, `DATE_OUT_OF_RANGE`·`STATION_NOT_FOUND`·`INVALID_TIME`·`INVALID_REQUEST`·`TOOL_NOT_ALLOWED`·`PREDICTION_NOT_READY`가 `isError` 결과, 프롬프트에 SKILL 본문·주입 시각·예측 가능 기간, 리소스 = 도구 본문. HTTP: 토큰 없음·틀림·형식 오류 `401`, 요청 제한 `429`, 토큰 미설정 시 `/mcp` 없음, `.gpu.lock` 중에도 응답(채팅은 `503`). stdio 콘솔 진입점 실행 |
| Gemini 백엔드 (`tests/test_aui_gemini.py`) | 외부 호출 없이 `requests.post` 대체: 요청 변환(시스템 지시, 도구 선언, 연속 도구 결과 한 턴 묶기, `thoughtSignature` 보존), 응답 변환(함수 호출·텍스트·사고 부분 제외·차단), 키는 헤더로만·오류에 미노출, 429·5xx·연결 실패·JSON 오류 1회 재시도, `.env` 키 로더. 질문별 백엔드 선택, `.gpu.lock` 중 Gemini만 응답, 미설정 `BACKEND_UNAVAILABLE`, 기본값 검증, 하루 상한 `429`, Gemini 도구 루프 |
| 도구 레지스트리 (`tests/test_aui_tools.py`) | 중복 이름 거부, 미허용 도구 `403 TOOL_NOT_ALLOWED`, 핸들러 오류의 구조화, 스키마 정합성, 주입한 `ToolExecutor` 경유 실행 |
| WebUI 연동 | 노선망 예측 24시간 정합성, 운행 외 시간대가 등급 경계에 무영향, 요일 유형별 기준값·활성 포인터·손상 프로파일 `null`, 공휴일 판정, 달력 기간 검증, 운영 산출물 유무·손상, `/ui` 정적 제공과 `app.js` 호출 경로-라우트 일치 |

---

## 6. MCP 서버 (`api/mcp_server.py`)

개인 AI 비서가 4.8절과 같은 읽기 전용 조회 도구를 [Model Context Protocol](https://modelcontextprotocol.io)로 쓸 수 있게 합니다. 도구 이름·설명·입력 스키마는 `api/tools.py` 레지스트리를 그대로 쓰므로 AUI와 MCP의 도구 정의는 한 벌입니다. MCP 서버에는 LLM이 없고 조회는 GPU를 쓰지 않으므로, 모델 갱신 중(`.gpu.lock`)에도 응답합니다.

### 6.1 전송 방식

| 방식 | 실행 | 용도 |
| --- | --- | --- |
| stdio | `uv run busan-metro-mcp` (`--predictions <경로>`로 저장소 지정, 기본은 운영 예측 파일) | 같은 PC의 비서가 하위 프로세스로 실행 |
| Streamable HTTP | API 서버(`uvicorn ... api.app:app`)의 `/mcp`. JSON 응답 모드 | 원격 비서. 기존 API 포트와 Tailscale Funnel을 그대로 사용 |

`/mcp`는 `BUSAN_METRO_MCP_TOKEN`이 설정된 경우에만 열립니다. 설정하지 않으면 경로가 없고(`404`), REST API와 WebUI는 그대로 동작합니다.

| 환경 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `BUSAN_METRO_MCP_TOKEN` | (없음) | 원격 MCP Bearer 토큰. 비어 있으면 `/mcp`를 열지 않음. 커밋·로그 출력 금지 |
| `BUSAN_METRO_MCP_RATE_LIMIT_PER_MINUTE` | `60` | `/mcp` 클라이언트 IP별 분당 HTTP 요청 수. `0`이면 제한 없음. `AUI_RATE_LIMIT_EXEMPT` IP/CIDR은 제외 |

### 6.2 인증과 요청 제한

- 모든 `/mcp` 요청에 `Authorization: Bearer <BUSAN_METRO_MCP_TOKEN>` 헤더가 필요합니다. 토큰은 상수 시간 비교로 검사하고 응답·로그에 남기지 않습니다.
- 요청 제한을 인증보다 먼저 검사해 토큰 대입 시도도 제한합니다.

| HTTP | `code` | 발생 조건 |
| --- | --- | --- |
| 401 | `UNAUTHORIZED` | 토큰 없음, `Bearer`가 아닌 형식, 틀린 토큰. `WWW-Authenticate: Bearer` 헤더 포함 |
| 429 | `RATE_LIMITED` | IP별 분당 요청 수 초과. `Retry-After` 헤더 포함 |

### 6.3 제공 기능

| 종류 | 이름 | 내용 |
| --- | --- | --- |
| Tool | `get_model_info`, `search_stations`, `list_stations`, `get_predictions`, `get_predictions_by_minute`, `get_calendar` | 4.8절 도구와 같음. 모두 읽기 전용 표시(`readOnlyHint`) |
| Prompt | `busan-metro-guide` | `SKILL.md` + 현재 KST 시각, 가까운 날짜 달력표, `model-info`(예측 가능 기간), 도구 사용 규칙. AUI 시스템 프롬프트와 같은 문구 |
| Resource | `busan-metro://stations` | 역 목록 JSON (`list_stations` 결과) |
| Resource | `busan-metro://model-info` | 저장소 메타데이터 JSON (`get_model_info` 결과) |

예측 가능 기간은 고정값이 아니라 저장소의 `available_from`~`available_to`입니다. 비서는 `busan-metro-guide` 프롬프트나 `get_model_info`로 확인합니다.

### 6.4 도구 결과 형식

- 성공: `isError: false`. `structuredContent`는 REST·AUI 도구와 같은 본문입니다(본문이 배열이면 `{"result": [...]}`). `content[0].text`는 같은 본문의 JSON 문자열입니다.
- 실패: `isError: true`. `structuredContent`와 `content[0].text`는 `{"code", "message", "status_code"}`입니다. `code`는 3.2절과 `TOOL_NOT_ALLOWED`(`403`, 없는 도구)를 씁니다.
- 리소스 읽기가 저장소 미준비 등으로 실패하면 MCP 오류(`-32603`)를 돌려주며 `data`에 같은 `{"code", "message", "status_code"}`를 담습니다.

### 6.5 Gemini API 비서 연결

두 방식 모두 질문과 도구 결과가 Google로 전송됩니다.

**(a) 비서 프로그램이 MCP 클라이언트를 직접 여는 방식** (`google-genai` Python SDK의 실험 기능, 비동기 호출만 지원). 초기화한 `ClientSession`을 `tools`에 넣으면 SDK의 자동 함수 호출이 MCP 도구를 실행합니다. 이 방식에서는 토큰이 비서 프로그램 안에만 있습니다.

```python
import os

from google import genai
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
import httpx2


async def ask(question: str) -> str:
    headers = {"Authorization": f"Bearer {os.environ['BUSAN_METRO_MCP_TOKEN']}"}
    async with httpx2.AsyncClient(headers=headers) as http_client:
        async with streamable_http_client(
            "https://<API 공개 주소>/mcp", http_client=http_client
        ) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                guide = await session.get_prompt("busan-metro-guide")
                response = await genai.Client().aio.models.generate_content(
                    model="<Gemini 모델명>",
                    contents=question,
                    config=genai.types.GenerateContentConfig(
                        system_instruction=guide.messages[0].content.text,
                        tools=[session],
                    ),
                )
                return response.text
```

같은 PC에서 실행하면 `streamable_http_client` 대신 `mcp.client.stdio.stdio_client(StdioServerParameters(command="uv", args=["run", "busan-metro-mcp"]))`를 쓸 수 있고 토큰이 필요 없습니다.

**(b) Gemini API가 원격 MCP 서버를 직접 부르는 방식** (Interactions API의 `mcp_server` 도구, Streamable HTTP만 지원). Google 서버가 `/mcp`를 호출하므로 Funnel 공개 주소가 필요하고, `headers`에 넣은 토큰도 Google로 전송됩니다. 서버 이름에는 `-`를 쓰지 않습니다.

```python
tools = [
    {
        "type": "mcp_server",
        "name": "busan_metro",
        "url": "https://<API 공개 주소>/mcp",
        "headers": {"Authorization": "Bearer <BUSAN_METRO_MCP_TOKEN>"},
    }
]
```

연결 확인은 MCP Inspector(`npx @modelcontextprotocol/inspector`)로 같은 주소와 헤더를 넣어 `tools/list`, `tools/call`, `prompts/get`을 직접 호출합니다.
