# 자연어 AUI·WebUI 개편 계획서 (MCP·분 단위·장기 예측·Gemini)

작성일: 2026-12-21 (개정 2)
대상 영역: `busan_metro_congestion/api/`, `skills/busan-metro/`, `web/`, `docs/`, `tests/` (`track:main`, `area:api`·`area:ui`·`area:docs`)
관련 Issue: 총괄 #51, 단계별 #45~#50 (11장), 운영 모델 변경 #44

## 1. 목적

1. 예측 조회 도구를 MCP 서버로 노출해 **개인 AI 비서의 보조 도구**로 쓴다. 기존 방식과 MCP 경유 방식의 **응답속도 차이**를 측정한다.
2. 자연어 AUI가 WebUI처럼 **1시간보다 짧은 단위(기본 10분)** 로 답하게 한다.
3. 운영 모델 변경(#44)으로 예측 기간이 14일에서 **약 1년**으로 늘어나는 데 맞춰, AUI·Skill·WebUI의 14일 가정을 없앤다.
4. 로컬 Ollama 모델 외에 **Google Gemini API(상용 모델)** 로도 챗봇을 쓸 수 있게 한다.
5. 위 변경을 반영해 **WebUI를 개편**한다.

## 2. 현재 구조

### 2.1 도구 호출 경로

```text
WebUI 채팅 ─► POST /api/v1/chat ─► AuiChatService.ask()
                                     ├─ .gpu.lock 있으면 503 MODEL_UPDATING
                                     ├─ Ollama /api/chat (tools = AUI_TOOL_DEFINITIONS, Ollama 형식)
                                     └─ tool_calls ─► _execute_tool() ─► 같은 프로세스의 Python 함수 직접 호출
```

- 도구 4종: `get_model_info`, `search_stations`, `list_stations`, `get_predictions` (`api/aui.py`)
- 도구 정의(`AUI_TOOL_DEFINITIONS`), 허용 목록(`AUI_ALLOWED_TOOLS`), 실행 분기(`_execute_tool`)가 `aui.py` 안에 따로따로 있다.
- LLM 백엔드는 `ChatCompletionClient` 프로토콜 뒤에 `OllamaChatClient` 하나뿐이다. 메시지 형식은 Ollama 형식이다.
- MCP는 저장소 어디에서도 쓰지 않는다.
- `api/app.py`가 `aui.py`의 `query_station_predictions`를 import해 REST `/predictions`와 공유한다. `tests/test_aui_chat.py`, `tests/test_ops_agent.py`도 `aui.py`를 import한다.

### 2.2 시간 단위

- 예측 저장소는 `target_hour` 1~24의 **시간당 승차+하차 합계**만 가진다(`hour=h`는 h시~h+1시, `hour=24`는 다음 날 00~01시).
- WebUI 10분 단위 값은 브라우저(`web/assets/app.js`의 `evalPchipAtMins`)가 계산한다.
  - 24개 정시 값을 `Math.round`로 정수화한 뒤 Fritsch–Carlson PCHIP으로 보간한다.
  - `hour=h` 값을 **h:00 한 점**에 둔다. 예: 08~09시 합계를 08:00에 둔다.
  - 00:00~00:59는 `hour=24` 값으로 고정하고, 0 미만은 0으로 자른다.
- AUI는 시간 단위 도구만 있고, SKILL.md 원칙 1과 `scenarios.md` 체크리스트가 보간을 금지한다. 그래서 같은 질문에 WebUI는 "08:20 전후", AUI는 "08~09시"로 답이 갈린다.

### 2.3 14일 가정

| 위치 | 내용 |
| --- | --- |
| `api/aui.py` `_build_system_prompt` | `build_calendar_table(now, days=14)`만 넣고 "상대 날짜는 반드시 표에서 찾는다(암산 금지)"고 지시. 15일 이후 날짜는 해석 근거가 없다 |
| `web/assets/app.js` 1469~1478행 | 대시보드 날짜 목록 = 오늘부터 14일 + 그 뒤 공휴일 2일 |
| `web/assets/app.js` 1511~1512행 | 달력 조회 범위 = 60일 |
| `web/README.md` | 위 날짜 목록 설명 |
| `web/assets/app.js` 585행, 운영 콘솔 모델 표시 | `--days 14`, Tier·LSTM 문구 → **#44 담당** |

### 2.4 운영 모델 변경(#44)에서 넘어온 조건

- 운영 폴더(`ops/`, `modeling/`, `scripts/`, `configs/`)는 이 작업에서 건드리지 않는다.
- 질문 입력(역·날짜·시간대), `/api/v1` 엔드포인트, `model-info` 필드는 유지될 예정이다.
- 예측 파일 스키마(`modeling/predict.py`의 `PREDICTION_SCHEMA` 9열)는 API가 정확히 일치할 때만 읽는다(`validate_predictions_df`). #44에서 "사용 모델", "예측 거리" 열 추가를 검토 중이다. **이 작업은 스키마를 바꾸거나 새 열에 의존하지 않는다.** 필요해지면 사용자 확인 후 #44와 함께 바꾼다.
- 혼잡 등급 하한은 파일 전체 예측값의 분위수다(`api/predictions.py`의 `_congestion_thresholds`). 1년 치가 들어가면 계절이 섞인다. 기준 변경 여부는 #44에서 검토한다. 이 작업의 새 도구는 등급을 쓰지 않는다.
- 예측 파일은 약 3.7만 행에서 약 98만 행(1년)으로 늘어난다. API는 파일 전체를 메모리에 올린다.
- 먼 날짜 예측은 전년 실적 기반이라 가까운 날짜보다 덜 정확하다.

## 3. 설계 원칙

- **도구 정의는 한 곳(레지스트리)에 둔다.** Ollama·Gemini·MCP는 같은 레지스트리를 각자 형식으로 변환해 쓴다.
- **운영 AUI는 직접 호출을 유지한다.** MCP는 외부 호스트(개인 비서)용으로 덧붙인다. 속도 비교를 위해 AUI의 도구 실행부만 교체 가능하게 만든다(`ToolExecutor`).
- **수치·날짜 계산은 서버가 한다.** 보간, 합계, 피크, 날짜 해석, 예측 거리 계산은 결정론적 코드로 하고, LLM은 결과를 옮기기만 한다.
- **고정 기간을 쓰지 않는다.** 예측 가능 기간은 항상 `model-info`의 `available_from`~`available_to`를 쓴다.
- **LLM 백엔드는 교체 가능하게 둔다.** `ChatCompletionClient` 프로토콜 뒤에 Ollama·Gemini 구현을 둔다. GPU 잠금은 로컬 GPU를 쓰는 Ollama에만 적용한다.

## 4. 1단계: 도구 레지스트리 분리 (`refactor/aui-tool-registry`)

동작 변화 없음, 의존성 추가 없음.

### 4.1 변경

- `busan_metro_congestion/api/tools.py` 신설
  - `ToolSpec`: `name`, `description`, `input_schema`(JSON Schema), `handler`
  - `ToolResult`: `status_code`, `body`
  - `ToolRegistry`
    - `specs()`: 등록된 도구 목록을 돌려준다.
    - `ollama_definitions()`: 현재 `AUI_TOOL_DEFINITIONS`와 같은 형식을 만든다.
    - `execute(name, arguments) -> ToolResult`: 허용 목록 검사, 인자 파싱, `ApiError`·`PredictionStoreUnavailableError`를 구조화된 오류로 바꾸는 처리를 모두 맡는다.
  - `aui.py`에서 옮길 것: `query_station_predictions`, `summarize_predictions`, `search_stations_structured`, `_parse_int_arg`, 별칭표
- `ToolExecutor` 프로토콜: `execute(name, arguments) -> tuple[dict, ChatToolTrace]`
  - 기본 구현 `InProcessToolExecutor(registry)`
  - `AuiChatService(..., tool_executor=None)`이면 기본 구현을 쓴다.
- 런타임 프롬프트(현재 시각, 달력표, model-info) 생성을 `api/prompting.py`의 공용 함수로 뺀다. Gemini 백엔드(6단계)와 MCP prompt(5단계)가 같은 문구를 쓰게 하기 위해서다.
- `aui.py`에는 세션과 LLM 루프만 남긴다. 런타임 규칙 문구의 도구 이름도 레지스트리에서 만든다.
- `app.py`, `tests/test_aui_chat.py`, `tests/test_ops_agent.py`의 import 경로를 정리한다.

### 4.2 테스트

- 기존 `tests/test_aui_chat.py` 전체가 동작 변화 없이 통과한다.
- `ollama_definitions()`의 도구 이름·`required` 필드가 각 `ToolSpec` 스키마와 일치하는지 확인한다.
- 레지스트리에 없는 도구는 `403 TOOL_NOT_ALLOWED`를 돌려주고 핸들러가 실행되지 않는지 확인한다.
- `AuiChatService`가 주입된 `ToolExecutor`를 실제로 쓰는지 확인한다. 기록용 실행기를 넣고 가짜 LLM 클라이언트로 도구 호출 1회를 흘려 본다.

### 4.3 완료 기준

- 4종 검사(`ruff format`, `ruff format --check`, `ruff check`, `pytest`)를 통과한다.
- REST·AUI 응답 JSON이 바뀌지 않는다.

## 5. 2단계: 장기 예측 기간 대응 (`feat/aui-long-horizon`)

의존성 추가 없음. #44의 예측 기간 확장과 독립적으로 먼저 진행할 수 있다(14일 데이터에서도 동작해야 한다).

### 5.1 날짜 해석 도구 `get_calendar`

기존 REST `GET /api/v1/calendar`(`date_from`, `date_to`, 최대 92일, `CalendarDay` 목록)를 도구로 감싼다.

| 인자 | 형식 | 설명 |
| --- | --- | --- |
| `date_from` | `YYYY-MM-DD`, 필수 | 시작일 |
| `date_to` | `YYYY-MM-DD`, 선택 | 종료일(포함). 생략 시 `date_from` 하루. 최대 92일(기존 `MAX_CALENDAR_SPAN_DAYS`) |

- 응답: 기존 `CalendarDay` 필드(`date`, `weekday`, `is_weekend`, `is_holiday`, `day_type`)에 도구 전용 파생 필드를 더한다: 한국어 요일(`weekday_ko`), `in_prediction_range`(`available_from`~`available_to` 안인지), `days_from_today`.
- 범위 오류는 기존과 같은 `422 INVALID_DATE_RANGE`를 쓴다. 달력 마스터 범위 밖 날짜는 기존처럼 `is_holiday: null`이다.
- REST `/calendar` 응답은 바꾸지 않는다(WebUI가 쓰고 있다).

### 5.2 프롬프트와 Skill

- 프롬프트의 달력표는 가까운 날짜(오늘부터 14일) 빠른 참조용으로만 남긴다. "표에 없는 날짜, 월·주 단위 표현('3월 둘째 주 토요일')은 `get_calendar`로 확인한다"는 규칙을 추가한다.
- SKILL.md·`scenarios.md`·도구 설명에서 "14일" 같은 고정 기간 표현을 없애고 `model-info` 값을 쓰게 한다.
- 먼 날짜 안내 규칙을 추가한다. 기준 일수(예: N일 이상이면 "전년 실적 기반이라 가까운 날짜보다 덜 정확하다" 한 줄)는 #44 확인 실험 결과로 정한다. 그 전에는 설정값(`AUI_FAR_DATE_NOTICE_DAYS`)으로 둔다.

### 5.3 예측 거리 표시 `lead_days`

- `get_predictions`(와 3단계의 분 단위 도구) 응답에 `lead_days`를 추가한다. 값은 `date - generated_at(KST 날짜)`이다. 예측 파일 열을 추가하지 않고 서버가 계산한다.
- 응답에 `far_date_notice: true/false`를 함께 넣어, LLM이 기준 일수를 직접 비교하지 않게 한다.
- REST `/predictions` 응답에도 같은 필드를 추가한다. 기존 필드는 그대로 두고 필드만 더하므로 하위 호환이다. `docs/API_SPEC.md`를 갱신한다.

### 5.4 테스트

- `get_calendar`: 공휴일·주말·`day_type`이 REST `/calendar`와 같은지, 예측 기간 안팎 표시, 92일 이상·역순 범위 거부, 달력 마스터 범위 밖의 `is_holiday: null`
- 프롬프트에 "14"가 고정 기간으로 들어가지 않고 `model-info` 기간이 들어가는지 확인한다(`now_provider`와 저장소 기간을 바꿔 가며).
- `lead_days`·`far_date_notice` 경계: 기준 일수 바로 아래·같음·위
- 가짜 LLM이 `get_calendar` → `get_predictions` 순서로 부르는 AUI 흐름

## 6. 3단계: 분 단위 도구 (`feat/aui-minute-predictions`)

의존성 추가 없음.

### 6.1 보간 모듈 `busan_metro_congestion/api/interpolation.py`

- `app.js`의 `evalPchipAtMins`와 같은 결과를 내는 Python 구현을 만든다.
  - 입력 정수화는 `Math.round`(0.5에서 +∞ 방향 반올림)와 같게 한다. Python `round()`(은행가 반올림)를 쓰지 않는다.
  - 기울기는 Fritsch–Carlson 방식이고 양 끝은 한쪽 차분이다.
  - 00:00~00:59는 `hour=24` 값으로 고정하고, 결과는 0 미만을 0으로 자른 뒤 반올림한다.
- 기준점(anchor)은 **결정 사항 D1**에 따른다. D1에서 구간 중앙을 고르면 `app.js`도 같은 PR에서 바꾼다.
- 순수 함수로 두고 24개 값 리스트를 입력으로 받는다.

### 6.2 도구 `get_predictions_by_minute`

| 인자 | 형식 | 설명 |
| --- | --- | --- |
| `station_id` | int, 필수 | 역 번호 |
| `date` | `YYYY-MM-DD`, 필수 | 운행일(KST) |
| `times` | `["HH:MM", ...]`, 선택 | 특정 시각 조회. `24:00` 허용 |
| `step_minutes` | 5·10·15·30 중 하나, 기본 10 | `times`가 없을 때 05:00~24:00 슬롯 간격 |

응답(초안):

```json
{
  "station_id": 119, "station_name": "서면", "line_num": 1, "date": "2026-12-01",
  "model_version": "...", "generated_at": "...", "lead_days": 1, "far_date_notice": false,
  "method": "pchip", "anchor": "hour_start", "basis": "hourly_rate",
  "slots": [
    {"time": "08:10", "target_datetime": "2026-12-01T08:10:00+09:00",
     "value": 4021, "is_interpolated": true, "source_hours": [8, 9]}
  ],
  "summary": {
    "peak_slot": {"time": "08:20", "value": 4310},
    "quiet_top3_slots_06_22": [{"time": "21:40", "value": 610}]
  }
}
```

- `basis: "hourly_rate"`: 값은 "그 시각 무렵의 시간당 환산 인원"이다. "그 10분 동안 몇 명"이 아니다.
- 정시 슬롯은 `is_interpolated: false`이고 값이 시간 단위 예측과 같다.
- 혼잡 등급은 넣지 않는다(2.4절).
- 오류
  - 05:00 이전·24:00 이후, `HH:MM` 형식 오류, 허용되지 않은 `step_minutes`는 `422 INVALID_TIME`(신규 코드)을 돌려준다.
  - 그 밖의 오류는 `get_predictions`와 같은 코드를 쓴다.
- 같은 조회를 REST로도 연다: `GET /api/v1/predictions/minutely`. `docs/API_SPEC.md`에 명세를 추가한다.

### 6.3 Skill·프롬프트

- SKILL.md 원칙 1을 바꾼다. LLM이 직접 추정·보간하는 것은 계속 금지하되, `get_predictions_by_minute`가 돌려준 보간값은 출처를 밝히면 쓸 수 있게 한다.
- 4장(시간 표현 해석)에 새 표현을 넣는다.
  - "8시 10분", "8시 반쯤"은 `times`로 조회한다.
  - "몇 시 몇 분쯤 가장 붐벼?"는 `step_minutes=10`으로 조회해 `summary.peak_slot`을 쓴다.
  - "몇 시에"처럼 정시 수준 질문은 기존 `get_predictions`를 쓴다.
- 답변 예시: "08:10 무렵 시간당 환산 약 4,021명(정시 예측을 보간한 값)". "10분 동안 4,021명"처럼 말하지 않는다.
- `references/scenarios.md`에 분 단위 시나리오를 추가한다: 특정 분 조회, 10분 단위 피크, 한산 추천, 범위 밖 시각, `24:00`.

### 6.4 WebUI 정합

- `scratch/mcp-aui-integration/parity/`에 node 스크립트를 둔다. `app.js`의 보간 함수로 고정 입력(샘플 역 2~3개, 경계 시각 포함) 결과를 뽑는다.
- 뽑은 기대값 수십 개를 테스트 파일에 상수로 넣고 pytest가 Python 구현과 비교한다. AGENTS.md 규칙상 테스트 데이터는 `data/samples/`·`data/reference/`만 쓰므로 별도 픽스처 폴더는 만들지 않는다. CI에는 node가 없어서 기대값은 미리 생성해 둔다.

### 6.5 테스트

- 정시 슬롯이 시간 단위 예측과 정확히 같은지 확인한다.
- 인접 정시 사이에서 단조이고 두 정시 값 범위를 벗어나지 않는지 확인한다(PCHIP 성질).
- 경계를 확인한다: 05:00, 24:00, 00:30(거부), 04:59(거부), `step_minutes=7`(거부).
- `app.js` 기대값과 같은지 확인한다.
- `summary`가 `slots`에서 계산한 값과 같은지, REST와 도구 응답 본문이 같은지 확인한다.
- 가짜 LLM이 새 도구를 호출하는 AUI 흐름을 확인한다.

## 7. 4단계: MCP 서버와 응답속도 비교 (`feat/mcp-server`)

**사전 승인 필요(D5)**: `mcp` 패키지 추가로 `pyproject.toml`·`uv.lock` 변경, 콘솔 스크립트 `busan-metro-mcp` 추가.

### 7.1 서버 `busan_metro_congestion/api/mcp_server.py`

- SDK: 공식 `mcp` Python SDK. 버전과 API는 도입 시점의 문서로 다시 확인한다.
- 도구: 레지스트리의 `ToolSpec`을 그대로 등록한다. FastMCP 데코레이터(함수 시그니처에서 스키마 추론) 대신 저수준 `list_tools`/`call_tool` 핸들러를 써서 레지스트리 JSON Schema를 그대로 쓴다. 이렇게 해야 스키마가 두 벌로 갈라지지 않는다.
- 결과 매핑
  - 성공: 본문 JSON을 `structuredContent`로, 같은 내용을 텍스트로 함께 돌려준다.
  - 실패: `isError: true`와 `{code, message, status_code}`를 돌려준다.
- Prompt `busan-metro-guide`: SKILL.md와 런타임 정보(현재 KST 시각, 가까운 날짜 달력표, model-info)를 1단계 `prompting.py`로 렌더링한다.
- Resource: `busan-metro://stations`, `busan-metro://model-info`
- 모델 갱신 중 동작은 D4에 따른다. 권장안은 계속 응답이다. MCP 서버에는 LLM이 없고, 예측 파일은 운영 파이프라인이 원자적으로 교체하기 때문이다.

### 7.2 Transport

- **stdio** (기본): `uv run busan-metro-mcp`. 같은 PC의 개인 비서가 하위 프로세스로 띄운다.
- **Streamable HTTP** (D2 결정 시): 별도 포트 또는 `app.py`에 `/mcp`로 마운트한다.
  - 외부 공개(Tailscale Funnel)를 하면 Bearer 토큰 인증을 둔다. 토큰은 환경 변수로만 받고 로그에 남기지 않는다.
  - IP별 요청 제한은 기존 `SlidingWindowRateLimiter`를 재사용하고, 읽기 전용 도구만 노출한다.

### 7.3 개인 비서 연결

- D3에서 정한 비서의 설정 예시를 `docs/API_SPEC.md`(MCP 절)와 `web/README.md`에 둔다.
- 연결 확인: MCP Inspector로 `tools/list`, `tools/call`, `prompts/get`을 직접 호출해 본다.

### 7.4 테스트

- SDK의 in-memory 클라이언트 세션으로 확인한다(프로세스·네트워크 없음).
  - `tools/list`의 이름·입력 스키마가 레지스트리와 일치한다.
  - 각 도구의 `tools/call` 결과가 `ToolRegistry.execute` 본문과 같다.
  - `DATE_OUT_OF_RANGE`, `STATION_NOT_FOUND`, `PREDICTION_NOT_READY`, `INVALID_TIME`이 `isError` 결과로 전달된다.
  - `prompts/get busan-metro-guide`가 주입된 `now_provider` 날짜와 SKILL.md 본문을 포함한다.
- HTTP transport를 넣으면 토큰 없음·틀린 토큰은 401, 요청 제한 초과는 429인지 확인한다.

### 7.5 응답속도 비교 (scratch, PR 없음)

비교 대상:

| 경로 | 설명 |
| --- | --- |
| P0 | 현재 방식. `AuiChatService` + `InProcessToolExecutor` |
| P1 | `AuiChatService` + `McpToolExecutor`(stdio). MCP 서버를 하위 프로세스로 띄우고 세션을 유지한다 |
| P2 | `AuiChatService` + `McpToolExecutor`(Streamable HTTP, localhost) |
| P3 (참고) | 개인 비서가 MCP로 연결. 모델이 달라 P0와 직접 비교하지 않고 체감·성공률만 기록한다 |
| P4 (참고) | P0와 같은 경로에서 LLM만 Gemini로 교체(6단계 후). 모델 차이 비교용 |

- `McpToolExecutor`는 측정 전용이라 `scratch/mcp-aui-integration/bench/`에 둔다. 동기 `AuiChatService`에서 비동기 MCP 클라이언트를 쓰려면 이벤트 루프 스레드가 필요한데, 이 복잡도를 운영 패키지에 넣지 않기 위해서다.
- P0·P1·P2는 같은 Ollama 모델, 같은 프롬프트, 같은 도구 스키마를 쓴다. 따라서 차이는 도구 전달 방식에서만 생긴다.

측정 항목:

1. **도구 단위 지연** (LLM 제외)
   - 각 도구와 대표 인자 조합을 경로별로 워밍업 후 200회 호출한다. p50, p95, p99를 기록한다.
   - 콜드 스타트는 따로 잰다: 서버 프로세스 기동, `initialize`, `tools/list`.
2. **E2E 질의 지연** (LLM 포함)
   - 질문 세트: `scenarios.md`의 정상 조회 6개, 실패 경로 3개, 분 단위 3개, 먼 날짜 2개.
   - 질문마다 경로별 10회씩 P0·P1·P2를 번갈아 실행해 Ollama 상태 변화를 상쇄한다.
   - 기록: `elapsed_ms`, LLM 호출 시간 합, 도구 실행 시간 합, 도구 라운드 수, 입력·출력 토큰 수.
3. **동등성 확인**: 경로 간 `tool_calls` 순서·인자와 답변 수치가 같은지 본다. 다르면 지연보다 이 차이를 먼저 기록한다.

데이터 규모 조건:

| 조건 | 예측 파일 | 목적 |
| --- | --- | --- |
| S | `data/samples/predictions/predictions_sample.parquet` (192행) | 기능·지연 기준선 |
| L | 샘플 역·시간 패턴을 1년 × 전 역으로 복제한 합성 파일(약 98만 행, scratch에서 생성) | #44 이후 규모에서의 서버 기동 시간, 첫 로드 시간, 메모리 사용량, 도구 지연 |

고정 조건:

- 기준 시각: `now_provider` 2026-11-30 19:00 KST (시나리오와 같게)
- Ollama: 같은 모델과 `num_ctx`, `temperature` 0, `keep_alive`로 상주, 첫 실행 1회 버림
- `.gpu.lock` 없음, 요청 제한 해제, 다른 GPU 작업 없음

가설과 판정:

- 가설: 도구 단위로는 P1·P2가 수 ms 느리다. E2E는 LLM 생성 시간(수 초)이 대부분이라 P0와 차이가 잡음 범위 안이다. L 조건에서는 첫 로드 시간과 메모리가 크게 늘 수 있다.
- 판정: 경로 간 E2E 중앙값 차이와 부트스트랩 95% 신뢰구간, 도구 단위 오버헤드가 E2E에서 차지하는 비율을 보고한다.
- 결과물: `scratch/mcp-aui-integration/bench/results/`에 JSON과 Markdown 표로 저장한다. 논문·발표에 쓸 경우 `artifacts/` 위치는 그때 정한다.

## 8. 5단계: Gemini API 백엔드 (`feat/aui-gemini-backend`)

### 8.1 변경

- `api/llm_gemini.py`에 `GeminiChatClient`를 만든다. 기존 `ChatCompletionClient` 프로토콜을 그대로 구현한다.
  - 입력 변환: Ollama 형식 메시지 → Gemini 형식. `system`은 `systemInstruction`, 어시스턴트의 `tool_calls`는 `functionCall` 부분, `tool` 메시지는 `functionResponse` 부분으로 바꾼다.
  - 도구 변환: 레지스트리 `ToolSpec` → `functionDeclarations`. 지금 스키마는 정수·문자열·정수 배열뿐이라 Gemini가 받는 스키마 범위 안이다. 변환 결과를 테스트로 고정한다.
  - 출력 변환: Gemini 응답의 `functionCall` → Ollama 형식 `tool_calls`.
  - 멀티턴 함수 호출에서 Gemini가 요구하는 부가 정보(예: thought signature)를 다음 요청에 되돌려 보내야 하는지 도입 시점 문서로 확인하고 처리한다.
  - 일시 오류(5xx, 429) 1회 재시도, 시간 초과, 오류 시 `LlmUnavailableError`는 Ollama 클라이언트와 같은 규칙을 따른다.
- 호출 방식은 D6에 따른다. 권장안은 `requests`로 REST API를 직접 호출하는 것이다(새 의존성 없음).
- API 키는 환경 변수 `GEMINI_API_KEY`(.env)로 받는다. 커밋·하드코딩·로그 출력을 하지 않는다. 로더 위치는 D7에 따른다.
- 백엔드 선택은 D8에 따른다.
  - 서버 기본값: 환경 변수 `AUI_LLM_BACKEND=ollama|gemini`
  - 요청별 선택을 허용하면 `ChatRequest`에 선택 필드 `backend`를 추가하고, `GET /api/v1/chat/backends`로 사용 가능한 백엔드와 모델명을 알려 준다.
- `.gpu.lock` 검사(`MODEL_UPDATING`)는 Ollama 백엔드에만 적용한다. Gemini는 로컬 GPU를 쓰지 않는다.
- Gemini 호출에는 별도 요청 제한(분당·일일 상한)을 둔다. 공개 배포에서 키 사용량이 무제한으로 늘지 않게 하기 위해서다.
- `ChatResponse.model`에 실제 사용 모델명(예: `gemini-…`)이 들어가게 한다.
- 문서: `.env.template`에 `GEMINI_API_KEY` 자리 추가, `docs/API_SPEC.md`·`web/README.md` 갱신, 질문이 Google로 전송된다는 안내.

### 8.2 테스트 (외부 실호출 없음)

- `requests.post`를 모킹해 요청 본문 변환을 검증한다: 시스템 지시, 도구 선언, 함수 호출·응답 왕복, 멀티턴 이력.
- Gemini 응답 픽스처(함수 호출, 일반 텍스트, 빈 응답, 안전 필터 차단, 5xx·429)를 넣어 Ollama 형식 결과와 오류 변환을 검증한다.
- 키가 없을 때 Gemini 백엔드 선택은 명시 실패하고, 키 값이 오류 메시지·로그에 나오지 않는지 확인한다.
- `.gpu.lock`이 있어도 Gemini 백엔드 요청은 처리되는지, Ollama 백엔드는 503인지 확인한다.
- Gemini 요청 제한 초과 시 429인지 확인한다.

## 9. 6단계: WebUI 개편 (`feat/webui-revamp`)

범위는 D9에 따른다. 아래는 기능상 꼭 필요한 항목이다.

### 9.1 Web 대시보드

- 날짜 선택: "오늘부터 14일 + 공휴일 2일" 목록(`app.js` 1469~1478행)을 `available_from`~`available_to` 전체를 고를 수 있는 달력형 선택기로 바꾼다. 공휴일·주말 표시와 빠른 이동(오늘, 다음 주말, 다음 공휴일)을 둔다.
- 달력 조회 범위 60일 고정(1511~1512행)을 선택한 달 기준 조회로 바꾼다.
- 먼 날짜를 고르면 "전년 실적 기반 예측" 안내 배지를 보여 준다. 기준은 2단계 `far_date_notice`와 같다.
- 분 단위 표시: D1에서 기준점을 바꾸면 그래프·피크 표시를 서버 보간과 맞춘다.

### 9.2 자연어 AUI 탭

- 모델 선택: "로컬 Gemma(Ollama)" / "Gemini" 전환(D8에서 요청별 선택을 허용할 때). 사용 가능한 백엔드는 `GET /api/v1/chat/backends`로 받는다. 고정 문구 "로컬 LLM이 …"(index.html 343·346·374행)를 선택한 백엔드에 맞춰 바꾼다.
- Gemini 선택 시 "질문이 Google 서버로 전송됩니다" 안내를 보여 준다.
- 트레이스 패널: 고정 3단계(역 해석 → 예측 조회 → 응답 생성)를 실제 `tool_calls` 목록 기반으로 바꾼다. `get_calendar`, `get_predictions_by_minute` 같은 새 도구도 그대로 표시된다.
- 예시 질문에 분 단위·먼 날짜 질문을 추가한다.

### 9.3 담당 밖

- 운영 콘솔의 모델 표시(Tier, LSTM 학습 단계, `--days 14` 문구)는 #44에서 고친다.

### 9.4 검증

- `tests/test_webui_api.py`에 새 엔드포인트(`/chat/backends`, `/predictions/minutely`) 연동을 추가한다. 달력 선택기는 기존 `/calendar`(최대 92일)를 달 단위로 나눠 부른다.
- 브라우저 수동 확인: 1년 범위 날짜 선택, 먼 날짜 배지, 백엔드 전환, 트레이스 표시. GitHub Pages 배포본(`deploy-webui.yml`)에서도 확인한다.

## 10. 결정 사항

PR A는 #53으로 열었다(2026-12-21, #52 병합 후 rebase). 도구 계층 속도 비교 결과는 `bench/RESULTS.md`.

| ID | 내용 | 선택지 (권장 먼저) | 필요 시점 |
| --- | --- | --- | --- |
| D1 | 보간 기준점 | (a) 구간 중앙(08:30)으로 옮기고 WebUI도 함께 수정 / (b) 지금처럼 정시 시작(08:00): 화면과 일치하지만 곡선이 30분 앞당겨짐 | **결정(2026-12-21): (a) 구간 중앙.** 서버 `api/interpolation.py`와 `app.js`를 함께 수정, 샘플 1,904개 시각에서 JS·Python 일치 확인 |
| D2 | MCP 노출 범위 | (a) 로컬 stdio만 / (b) Streamable HTTP + Funnel 공개 + 토큰 인증 | **결정(2026-12-21): (b) 원격 HTTP까지.** stdio도 함께 제공. 원격은 토큰 인증 필수 |
| D3 | 연결할 개인 AI 비서 | Claude Desktop, Claude Code, Open WebUI, 직접 만든 비서 등 | **결정(2026-12-21): Gemini API를 붙인 비서.** Gemini 쪽 MCP 연결 방식은 PR C 전에 확인 |
| D4 | MCP 도구의 모델 갱신 중 동작 | (a) 계속 응답 / (b) `MODEL_UPDATING` 반환 | **결정(2026-12-21): (a) 계속 응답.** 조회는 GPU를 쓰지 않고 REST도 갱신 중에 응답함 |
| D5 | 사전 승인: 의존성 | `pyproject.toml`·`uv.lock`에 `mcp` 추가, 콘솔 스크립트 추가. D6에서 SDK를 고르면 `google-genai`도 추가 | **승인(2026-12-21): `mcp` 추가·콘솔 스크립트.** `google-genai`는 D6 결정 후 |
| D6 | Gemini 호출 방식 | (a) `requests`로 REST 직접 호출(의존성 없음) / (b) 공식 `google-genai` SDK | 5단계 전 |
| D7 | Gemini 키 로더 위치 | (a) `config.py`의 `get_api_key`를 키 이름을 받도록 일반화(사전 승인 대상) / (b) `api/` 안에 별도 로더 | 5단계 전 |
| D8 | 백엔드 선택 방식 | (a) 서버 기본값 + WebUI에서 요청별 전환 / (b) 서버 설정으로만 선택 | 5단계 전 |
| D9 | Gemini 운영 조건 | 사용할 모델, 일일 호출·비용 상한, 공개 배포 방문자에게 허용할지, 무료 등급 사용 시 입력이 Google 제품 개선에 쓰일 수 있다는 약관 확인 | 5단계 전 |
| D10 | WebUI 개편 범위 | (a) 9장의 기능 변경 중심 / (b) 화면 구성·디자인까지 전면 재설계 | 6단계 전 |
| D11 | #44와 범위 정리 | #44의 "API·화면·AUI 14일 고정값 제거, 먼 날짜 안내" 항목을 #51로 넘긴다고 #44에 표시할지 | #44는 #52로 병합되어 닫힘. 따로 표시하지 않음 |

먼 날짜 안내 기준 일수는 #44 확인 실험 결과로 정한다(사용자 결정 대기 아님).

## 11. 진행 순서와 산출물

Issue 7개(#45~#51)는 유지하고, 비슷한 Issue를 PR 하나로 묶는다. PR 본문에 묶은 Issue마다 `Closes #N`을 적는다. 단계별 커밋은 Issue 단위로 나눠 리뷰하기 쉽게 한다.

| PR | 브랜치 | 묶는 Issue (단계) | 산출물 | 필요한 결정 |
| --- | --- | --- | --- | --- |
| A | `feat/aui-tools-revamp` | #45 (1), #46 (2), #47 (3) | `api/tools.py`, `api/prompting.py`, `ToolExecutor`, `get_calendar`, `lead_days`·`far_date_notice`, `api/interpolation.py`, 분 단위 도구·REST, Skill·시나리오 개정 | D1 |
| B | `feat/mcp-server` | #48 (4) | `api/mcp_server.py`, 콘솔 스크립트, MCP 테스트, 연결 문서, 속도 비교(scratch) | D2~D5 |
| C | `feat/gemini-webui-revamp` | #49 (5), #50 (6) | `api/llm_gemini.py`, 백엔드 선택, Gemini 요청 제한, 대시보드 날짜 선택·먼 날짜 배지, AUI 모델 선택·트레이스 | D5~D10 |

- 순서는 A → B → C를 권장한다. A가 먼저 들어가야 MCP 서버가 처음부터 새 도구를 함께 노출하고, C의 WebUI가 새 도구·필드를 쓸 수 있다. B와 C는 A 병합 후 서로 독립이다.
- 총괄 Issue #51은 C 병합 후 속도 비교 요약과 결정 사항을 정리하고 닫는다.
- 각 PR은 `uv run ruff format .`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pytest tests/ -q`를 통과해야 한다.
- 각 PR 전에 `main`을 다시 반영해 #44의 스키마·`model-info` 변경 여부를 확인한다.
