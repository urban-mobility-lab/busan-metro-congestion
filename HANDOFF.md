# 인계: 자연어 AUI·WebUI 개편 (MCP·분 단위·장기 예측·Gemini)

작성 2026-12-21. 이 문서는 인계 전용 브랜치 `docs/aui-revamp-handoff`에만 있고 **병합하지 않는다**.
같은 브랜치에 Git 미추적인 `scratch/mcp-aui-integration/`(계획서·벤치마크)도 강제로 추가해 두었다.

## 1. 한눈에 보기

| 단계 | Issue | PR | 상태 |
| --- | --- | --- | --- |
| 총괄 | #51 | — | 열림. PR C 병합 후 속도 비교 요약과 결정 사항을 정리해 닫는다 |
| A: 도구 레지스트리 분리 | #45 | #53 | **PR 열림, CI 통과, 리뷰·병합 대기** |
| A: 장기 예측 기간 대응 | #46 | #53 | 〃 |
| A: 분 단위 예측 도구 | #47 | #53 | 〃 |
| B: MCP 서버 + 속도 비교 | #48 | — | 도구 계층 속도 비교만 끝남(scratch). 정식 서버는 **다음 작업** |
| C: Gemini 백엔드 | #49 | — | 결정 D6~D9 대기 |
| C: WebUI 개편 | #50 | — | 결정 D10 대기 |

- 저장소: `urban-mobility-lab/busan-metro-congestion` (`gh` 명령에는 `--repo`를 붙인다).
- PR A 브랜치: `feat/aui-tools-revamp` (커밋 3개, Issue별 1개). `main`의 #52(#44 운영 모델 변경, 예측 기간 약 2년) 위로 rebase되어 있다.
- 계획서 원문: `scratch/mcp-aui-integration/PLAN.md` (1~11장, 결정표는 10장, PR 묶음은 11장).

## 2. 결정 사항 (사용자 확정)

| ID | 내용 | 결정 |
| --- | --- | --- |
| D1 | 분 단위 보간 기준점 | **구간 중앙(h:30)**. 서버와 WebUI 모두 반영함(PR A) |
| D2 | MCP 노출 범위 | **원격 Streamable HTTP까지** (stdio도 제공). 원격은 토큰 인증 필수 |
| D3 | 연결할 개인 비서 | **Gemini API를 붙인 비서** |
| D4 | 모델 갱신 중(`.gpu.lock`) MCP 동작 | **계속 응답**. 조회는 GPU를 쓰지 않고 REST도 갱신 중에 응답한다. `MODEL_UPDATING`은 Ollama 챗봇에만 적용 |
| D5 | `mcp` 의존성 추가 | **승인**: `pyproject.toml`·`uv.lock`에 `mcp`, 콘솔 스크립트 `busan-metro-mcp` 추가 가능 |
| D11 | #44에 범위 이관 표시 | #44가 #52로 병합되어 닫힘. 하지 않음 |

미결정(PR C 전에 사용자에게 물어야 함):

| ID | 내용 | 선택지(권장 먼저) |
| --- | --- | --- |
| D6 | Gemini 호출 방식 | (a) `requests`로 REST 직접 / (b) 공식 `google-genai` SDK (MCP 세션 연동이 필요하면 SDK 쪽이 유리할 수 있음, 확인 필요) |
| D7 | `GEMINI_API_KEY` 로더 위치 | (a) `config.py`의 `get_api_key` 일반화(**사전 승인 대상**) / (b) `api/` 안 별도 로더 |
| D8 | 백엔드 선택 방식 | (a) 서버 기본값 + WebUI 요청별 전환 / (b) 서버 설정으로만 |
| D9 | Gemini 운영 조건 | 모델명, 일일 호출·비용 상한, 공개 배포 방문자 허용 여부, 무료 등급 약관(입력이 제품 개선에 쓰일 수 있음) |
| D10 | WebUI 개편 범위 | (a) 기능 변경 중심(PLAN 9장) / (b) 화면·디자인 전면 재설계 |

## 3. 꼭 지킬 것

`AGENTS.md`·`CONTRIBUTING.md`가 기준이다. 이 작업에서 특히 중요한 것:

- **건드리지 않는 곳**: `ops/`, `modeling/`, `scripts/`, `configs/`(운영 파이프라인 담당 영역). `PREDICTION_SCHEMA`(9열)를 바꾸거나 새 열에 의존해야 하면 먼저 사용자에게 묻는다.
- **사전 승인**: `config.py`, `run_pipeline.py`, `docker/`, `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`. (`mcp` 추가는 D5로 승인됨. 그 외 변경은 다시 묻는다.)
- 비밀값(`.env`, `GEMINI_API_KEY`, MCP 토큰)은 커밋·하드코딩·로그 출력 금지. pandas 금지(Polars), 절대 경로 금지, 실패 테스트 skip/xfail 금지, 형식적 테스트 금지, 변경 이력성 주석 금지.
- 단위 테스트는 외부 실호출 없이 `data/samples/`, `data/reference/`만 쓴다.
- 완료 전: `uv run ruff format .` → `uv run ruff format --check .` → `uv run ruff check .` → `uv run pytest tests/ -q`. PR 전에는 `git worktree add <짧은 경로> <브랜치>`로 만든 깨끗한 체크아웃에서 다시 돌린다.
- 커밋: `태그: 한글 제목` + 본문, Issue별로 나누고 `Refs #N`. PR 본문에는 묶은 Issue마다 `Closes #N`, 템플릿 체크리스트, 라벨 `track:main` + `area:api`/`area:ui`.
- 커밋·푸시·PR·Issue 댓글 등 바깥으로 나가는 일은 사용자가 요청할 때만 한다.
- Issue는 잘게 유지하고 비슷한 Issue는 PR 하나에 묶는다(A·B·C).
- `scratch/`는 Git 미추적이 원칙이다. 이 인계 브랜치만 예외로 강제 추가했다.

## 4. PR A(#53)에서 바뀐 것 (다음 작업의 기반)

- `api/tools.py`: `ToolRegistry`·`ToolSpec`·`ToolDefinition`·`ToolResult`·`ToolExecutor` 프로토콜, `build_prediction_tools(...)`. 도구 6개: `get_model_info`, `search_stations`, `list_stations`, `get_predictions`, `get_predictions_by_minute`, `get_calendar`. 실패는 `ToolResult(status_code, {"code","message"})`로 구조화(미허용 도구 403 `TOOL_NOT_ALLOWED`, 저장소 문제 503 `PREDICTION_NOT_READY`).
- `api/prompting.py`: `build_runtime_addendum(now, store, tool_names)` — 현재 KST 시각, 가까운 날짜 달력표, model-info, 도구 규칙. **MCP Prompt에서 재사용할 것.**
- `api/interpolation.py`: 구간 중앙 PCHIP. `web/assets/app.js`의 `evalPchipAtMins`와 같은 규칙(JS `Math.round` 반올림 포함).
- REST 추가: `GET /api/v1/predictions/minutely`, 응답 필드 `lead_days`·`far_date_notice`(`BUSAN_METRO_FAR_DATE_NOTICE_DAYS`, 기본 14일 — 예측 기간이 2년으로 늘어 **잠정값**).
- AUI(`api/aui.py`)는 여전히 같은 프로세스에서 레지스트리를 직접 호출한다(Ollama는 MCP 클라이언트가 아님).

## 5. 다음 작업: PR B — MCP 서버 (#48), 브랜치 `feat/mcp-server`

#53이 병합되면 최신 `main`에서, 아직이면 `feat/aui-tools-revamp`에서 분기한다(후자면 #53 병합 후 rebase).

### 5.1 구현

1. `pyproject.toml`에 `mcp` 추가, `uv lock`, 콘솔 스크립트 `busan-metro-mcp`. (D5 승인됨)
2. `busan_metro_congestion/api/mcp_server.py`
   - **저수준 `Server`** 사용: 레지스트리 JSON Schema를 그대로 쓰기 위해서다(스키마 두 벌 금지).
   - 성공: 본문 JSON을 `structuredContent`와 텍스트(`json.dumps(..., ensure_ascii=False)`)로 함께 반환. 실패: `isError: true` + `{code, message, status_code}`.
   - Prompt `busan-metro-guide`: SKILL.md + `prompting.build_runtime_addendum`.
   - Resource: `busan-metro://stations`, `busan-metro://model-info`.
   - D4: `.gpu.lock`과 무관하게 응답.
3. Transport
   - stdio: `uv run busan-metro-mcp` (기본)
   - Streamable HTTP (D2): 별도 포트 또는 `app.py`에 `/mcp` 마운트 중 택일. **Bearer 토큰 인증 필수**(환경 변수로만 받고 로그 금지, 토큰 미설정이면 HTTP 모드 시작 거부). IP별 요청 제한은 기존 `SlidingWindowRateLimiter` 재사용. 응답 모드는 JSON(`json_response=True`)이 SSE보다 약 0.5ms 빠름.
4. 문서: `docs/API_SPEC.md` MCP 절, `docs/DIRECTORY_STRUCTURE.md`, `web/README.md` 또는 별도 연결 가이드(Gemini 비서 연결 예시 — D3).

### 5.2 테스트

- SDK in-memory 세션으로(프로세스·네트워크 없이): `tools/list` 이름·스키마 = 레지스트리, 각 `tools/call` 결과 = `ToolRegistry.execute` 본문, `DATE_OUT_OF_RANGE`·`STATION_NOT_FOUND`·`PREDICTION_NOT_READY`·`INVALID_TIME` → `isError`, `prompts/get`에 주입한 `now_provider` 날짜와 SKILL 본문 포함, `.gpu.lock`이 있어도 응답(D4).
- HTTP: 토큰 없음·틀린 토큰 401, 요청 제한 초과 429.

### 5.3 mcp SDK 2.x 주의 (scratch 시험 서버로 확인한 사실, mcp 2.4.0)

- `mcp.server.fastmcp`는 없다(2.x에서 `mcp.server.mcpserver.MCPServer`로 이름 변경). 1.x 예제를 그대로 쓰면 안 된다.
- 저수준: `Server("name", version=..., on_list_tools=async (ctx, params) -> ListToolsResult, on_call_tool=async (ctx, params: CallToolRequestParams) -> CallToolResult)`.
- stdio: `mcp.server.stdio.stdio_server()` → `server.run(read, write, server.create_initialization_options())`.
- HTTP: `server.streamable_http_app(json_response=..., streamable_http_path="/mcp", host=...)`가 Starlette 앱을 돌려준다(uvicorn으로 실행). 인증 관련 인자(`auth`, `token_verifier`)도 있으니 문서 확인.
- 클라이언트: `stdio_client(StdioServerParameters(...))`, `streamable_http_client(url)` 둘 다 `(read, write)`를 준다 → `ClientSession(read, write)`, `await session.initialize()`.
- 동작하는 예: `scratch/mcp-aui-integration/bench/mcp_server.py`, `run_bench.py`.

### 5.4 서버 시작 시간 문제 (PR B에서 판단)

stdio 서버 시작이 약 3.8초인데 그중 약 2.8초가 `api/predictions.py` → `modeling/predict.py`(`PREDICTION_SCHEMA`, `validate_predictions_df`) → `config.py` → **torch·lightgbm** import 때문이다(`python -X importtime`으로 확인). 줄이려면 스키마·검증을 가벼운 모듈로 옮겨야 하는데 `modeling/`·`config.py`를 건드리므로 **사용자 승인 후** 진행한다. 질문마다 드는 비용이 아니라서 PR B 필수 항목은 아니다.

## 6. 속도 비교 진행 상황

결과: `scratch/mcp-aui-integration/bench/RESULTS.md` (원자료 `bench/results/*.json`).

- **1단계 도구 계층(LLM 제외) — 완료.** 98만 행 합성 저장소 기준 MCP 오버헤드는 호출당 stdio +0.6~0.75ms, HTTP(JSON) +0.8~1.1ms, HTTP(SSE) +1.3~1.7ms. 저장소·응답 크기와 거의 무관. 세 MCP 방식의 반환 문자열은 직접 호출과 바이트 단위로 같았다.
- **결론(사용자와 합의)**: MCP는 질문당 수 ms만 늘린다. 도입 여부는 속도가 아니라 외부 비서 연동성과 운영 부담으로 판단한다.
- **2단계 질문 단위 시간 분해 — 남음.** 로컬 Ollama로 `scenarios.md` 질문을 돌려 LLM 시간·도구 시간·통신 시간·도구 라운드 수를 나눠 기록한다(PLAN 7.5의 P0·P1·P2). P1·P2에는 `AuiChatService`에 꽂을 `McpToolExecutor`(scratch 전용, 이벤트 루프 스레드 필요)를 만든다.
- **3단계 — PR C 후.** 같은 분해에 Gemini 줄을 추가하고, Gemini가 MCP를 직접 쓰는 경로를 검토한다.

재실행:

```bash
uv run python scratch/mcp-aui-integration/bench/make_synthetic_store.py <임시폴더>/predictions_980k.parquet
uv run --with mcp python scratch/mcp-aui-integration/bench/run_bench.py --predictions <임시폴더>/predictions_980k.parquet --date 2027-06-15 --label synthetic_979488rows --out scratch/mcp-aui-integration/bench/results/synthetic_980k.json
```

(`--with mcp`는 임시 설치라 프로젝트 의존성을 바꾸지 않는다. 98만 행 parquet은 재생성 가능해 커밋하지 않았다.)

## 7. 그 다음: PR C — Gemini + WebUI (#49, #50), 브랜치 `feat/gemini-webui-revamp`

D6~D10을 먼저 사용자에게 받는다. 상세는 PLAN 8장·9장.

- `api/llm_gemini.py` `GeminiChatClient`: 기존 `ChatCompletionClient` 프로토콜 구현, Ollama 형식 ↔ Gemini 형식 변환(시스템 지시, `functionCall`/`functionResponse`, 멀티턴 함수 호출에 필요한 부가 정보는 도입 시점 문서로 확인), 5xx·429 1회 재시도, `LlmUnavailableError`.
- `.gpu.lock` 검사는 Ollama 백엔드에만. Gemini는 별도 요청 제한(분당·일일). 질문이 Google로 전송된다는 안내.
- D3 관련: Gemini 쪽이 MCP 세션을 도구로 직접 받는지(SDK 기능) 확인하고, 가능하면 Gemini 경로에서 MCP 서버를 실제로 사용하는 방안을 검토한다.
- WebUI(#50): 날짜 선택을 `available_from`~`available_to` 전체 달력형으로(지금은 "오늘부터 14일 + 공휴일 2일", `web/README.md`에도 그 문구가 있음), 먼 날짜 배지(`far_date_notice`), 챗봇 모델 선택(`GET /api/v1/chat/backends`), 트레이스를 실제 `tool_calls` 기반으로, 예시 질문에 분 단위·먼 날짜 추가. 운영 콘솔 표시는 #44(#52) 담당이었음.

## 8. 바로 할 일 (순서)

1. 사용자가 #53을 리뷰·병합하면 로컬 `main` 갱신 후 `feat/mcp-server` 분기.
2. PR B 구현(5장) → 게이트 → 사용자 요청 시 푸시·PR(`Closes #48`).
3. 질문 단위 시간 분해(6장 2단계, scratch).
4. D6~D10 질문 → PR C.
5. PR C 병합 후 #51에 속도 비교 요약·결정 사항 정리하고 닫기(바깥 게시 전 사용자 확인).
