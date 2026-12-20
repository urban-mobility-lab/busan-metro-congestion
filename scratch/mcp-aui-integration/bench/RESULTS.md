# 도구 계층 응답속도 비교 (LLM 제외) — 2026-12-21

PLAN.md의 MCP 비교 중 1단계: LLM 없이 **도구 호출 1회가 LLM에 넘길 문자열을 받기까지** 걸리는 시간만 비교했다.

## 비교 대상

| 방식 | 내용 |
| --- | --- |
| `direct` | 지금 AUI 방식. 같은 프로세스에서 `ToolRegistry.execute` + `json.dumps` |
| `mcp_stdio` | 시험 MCP 서버(`mcp_server.py`)를 서브프로세스로 띄우고 stdio JSON-RPC로 호출 |
| `mcp_http_json` | 시험 MCP 서버를 별도 프로세스로 띄우고 Streamable HTTP(JSON 응답)로 호출 |
| `mcp_http_sse` | 같은 서버, Streamable HTTP 기본값인 SSE 응답 |
| `rest_http` | 참고용. 기존 FastAPI `/api/v1`을 httpx로 호출(MCP 프로토콜 없이 HTTP만 거칠 때) |

- MCP 서버는 AUI와 **같은 `ToolRegistry`** 를 그대로 노출한다. 세 MCP 방식 모두 6개 시나리오에서 돌려준 문자열이 `direct`와 바이트 단위로 같았다(`parity_with_direct` 전부 true).
- 시나리오별 예열 20회 후 300회 측정, 단일 클라이언트 순차 호출.
- 환경: WSL2(Linux 6.18), 32코어, Python 3.12.3, mcp 2.4.0(임시 설치, 프로젝트 의존성 미변경), FastAPI 0.165.0, Polars 2.0.0.
- 저장소: 샘플 192행(4역×2일), 합성 979,488행(114역×358일×24시간, `make_synthetic_store.py`).

## 1. 호출 1회 지연 (p50 / p95, ms)

### 합성 979,488행 (운영 1년 예측 규모)

| 시나리오 | 응답 크기 | direct | mcp_stdio | mcp_http_json | mcp_http_sse | rest_http |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `get_model_info` | 216 B | 0.02 / 0.02 | 0.73 / 0.86 | 0.85 / 1.01 | 1.31 / 1.53 | 0.57 / 0.72 |
| `search_stations` "서면" | 282 B | 0.01 / 0.01 | 0.63 / 0.74 | 0.79 / 1.02 | 1.30 / 1.63 | — |
| `get_predictions` 1시간 | 462 B | 2.14 / 2.40 | 2.83 / 3.11 | 3.16 / 3.41 | 3.67 / 4.04 | 2.82 / 3.10 |
| `get_predictions` 하루 | 3.1 KB | 2.23 / 2.49 | 2.97 / 3.29 | 3.21 / 3.48 | 3.75 / 4.01 | 2.87 / 3.14 |
| `get_predictions_by_minute` 10분 하루 | 15.7 KB | 2.98 / 3.22 | 3.69 / 3.93 | 4.04 / 4.53 | 4.65 / 5.03 | 3.53 / 3.76 |
| `get_calendar` 30일 | 5.5 KB | 0.06 / 0.06 | 0.75 / 0.88 | 0.92 / 1.07 | 1.41 / 1.63 | 0.55 / 0.68 |

### 샘플 192행

| 시나리오 | direct | mcp_stdio | mcp_http_json | mcp_http_sse | rest_http |
| --- | ---: | ---: | ---: | ---: | ---: |
| `get_model_info` | 0.02 | 0.69 | 0.82 | 1.30 | 0.51 |
| `search_stations` | 0.01 | 0.63 | 0.77 | 1.31 | — |
| `get_predictions` 1시간 | 0.93 | 1.69 | 1.92 | 2.44 | 1.57 |
| `get_predictions` 하루 | 1.01 | 1.66 | 1.95 | 2.44 | 1.58 |
| `get_predictions_by_minute` | 1.71 | 2.35 | 2.72 | 3.36 | 2.23 |
| `get_calendar` 30일 | 0.06 | 0.74 | 0.86 | 1.41 | 0.54 |

(p50, ms)

## 2. 시작·연결 비용 (5회)

| 항목 | 샘플 | 합성 98만 행 |
| --- | ---: | ---: |
| direct: 새 레지스트리 + 첫 호출(저장소 적재) | 0.02 s | 0.07 s |
| mcp_stdio: 프로세스 시작 → `initialize` | 3.80~3.83 s | 3.79~3.91 s |
| mcp_stdio: `tools/list` | 0.001 s | 0.001 s |
| mcp_stdio: 첫 호출(저장소 적재) | 0.01 s | 0.07~0.08 s |
| mcp_http: 떠 있는 서버에 새 세션 `initialize` + `tools/list` | 약 0.013 s | 약 0.013 s |

stdio 시작 3.8 s 중 약 2.8 s는 MCP가 아니라 import 경로 때문이다:
`api/predictions.py` → `modeling/predict.py`(`PREDICTION_SCHEMA`) → `config.py` → **torch·lightgbm** import
(`python -X importtime`으로 확인). 조회 서버에는 필요 없는 모듈이다.

## 3. 해석

1. **MCP가 더하는 비용은 호출당 약 0.6~1.7 ms로 거의 일정하다.** 저장소 크기(192행 ↔ 98만 행)나 응답 크기(0.2~16 KB)와 거의 무관하다. 98만 행 p50 기준 stdio +0.6~0.75 ms, HTTP(JSON) +0.8~1.1 ms, HTTP(SSE) +1.3~1.7 ms.
2. **같은 HTTP 위에서 MCP 프로토콜이 더하는 비용은 약 0.3~0.5 ms다**(HTTP(JSON) MCP vs REST). stdio MCP는 REST와 0~0.2 ms 차이로 비슷하다. 방식별 차이의 대부분은 "프로세스 경계를 넘느냐, HTTP를 거치느냐"에서 생긴다.
3. **98만 행에서 실제로 늘어난 건 조회 자체다**(`get_predictions` 약 1 ms → 2.2 ms). 모든 방식에 똑같이 더해진다.
4. **질문 하나 기준**: AUI의 보통 질문은 도구 2~3회(`search_stations` → `get_predictions` 등)이므로 MCP로 바꾸면 질문당 약 2~4 ms가 늘어난다. LLM 응답은 수 초 단위이므로 전체 응답시간에서는 측정 오차 수준일 것으로 본다(질문 단위 LLM 시간 분해는 2단계에서 측정).
5. **체감 차이가 날 수 있는 건 stdio 시작 시간(약 3.8 s)뿐이다.** 개인 AI 비서는 보통 앱 시작 때 stdio 서버를 한 번 띄우므로 질문마다 내는 비용은 아니다. import 경로를 가볍게 하면 약 1 s로 줄어들 것으로 추정된다(직접 확인 안 함).

## 4. 한계

- 단일 클라이언트 순차 호출만 쟀다. 동시 요청·여러 세션 부하는 보지 않았다.
- 합성 저장소는 샘플 모양을 복제해 압축이 잘 된다(2.7 MB). 실제 1년 예측 파일은 더 커서 첫 적재가 더 걸릴 수 있다(호출당 지연에는 영향 적음).
- 같은 컴퓨터 안(127.0.0.1)에서만 쟀다. 원격 MCP(HTTP)는 네트워크 왕복이 더해진다.
- MCP 서버는 시험용이다(인증·모델 갱신 중 동작·오류 매핑 등 D2~D5 미반영).

## 5. PR B에 넘길 점

- 전송 방식은 stdio를 기본으로, 원격이 필요하면 Streamable HTTP를 JSON 응답 모드로 쓰는 쪽이 가장 빠르다(SSE보다 약 0.5 ms 빠름).
- 조회 서버 시작 시 torch·lightgbm import를 피하려면 `PREDICTION_SCHEMA`·검증 함수를 가벼운 모듈로 분리해야 한다. `modeling/`과 `config.py`를 건드리는 일이라 #44 작업과 조율하고 사전 승인을 받아야 한다.

## 재실행

```bash
uv run python scratch/mcp-aui-integration/bench/make_synthetic_store.py <scratchpad>/predictions_980k.parquet
uv run --with mcp python scratch/mcp-aui-integration/bench/run_bench.py --predictions data/samples/predictions/predictions_sample.parquet --date 2026-12-01 --label sample_192rows --out scratch/mcp-aui-integration/bench/results/sample.json
uv run --with mcp python scratch/mcp-aui-integration/bench/run_bench.py --predictions <scratchpad>/predictions_980k.parquet --date 2027-06-15 --label synthetic_979488rows --out scratch/mcp-aui-integration/bench/results/synthetic_980k.json
```

원자료: `results/sample.json`, `results/synthetic_980k.json`
