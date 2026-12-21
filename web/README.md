# Busan-MetroFlow WebUI

빌드 없는 정적 WebUI입니다. 두 가지 방식으로 제공합니다.

- **로컬·서버 직접 접속**: 예측 조회 API 서버가 `/ui/`에서 함께 제공 (같은 출처, 설정 불필요)
- **공개 배포**: GitHub Pages(`https://urban-mobility-lab.github.io/busan-metro-congestion/`)가 화면을, GPU 서버의 공개 HTTPS 주소(Tailscale Funnel)가 API·자연어 AUI를 담당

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
- 날짜는 월 단위 달력에서 `model-info`의 예측 가능 기간(`available_from`~`available_to`) 중 오늘(KST) 이후 아무 날이나 고릅니다. 요일·공휴일은 `GET /api/v1/calendar`를 최대 기간(92일) 단위로 나눠 받으며, 가장 가까운 날·다음 주말·다음 공휴일로 바로 이동할 수 있습니다.
- 응답의 `far_date_notice`가 `true`인 날짜(예측 생성일로부터 `BUSAN_METRO_FAR_DATE_NOTICE_DAYS`일 이상 뒤)는 "전년 실적 기반 · N일 뒤 예측" 배지로 정확도가 낮을 수 있음을 알립니다.
- 혼잡 등급(여유·보통·주의·혼잡)은 저장소 전체 운행 시간대(05~24시) 예측값의 p50·p78·p92 분위수로 나눈 **상대 등급**입니다. 혼잡률(%)이 아닙니다.
- 회색 막대 "평시 기준"은 활성 모델의 학습 기간 (역 × 요일 유형 × 시간대) 평균입니다.
- 10분 단위 값은 시간대 예측값(h시~h+1시 합계)을 구간 중앙 h:30에 두고 단조 3차 보간(PCHIP)한 **그 시각 무렵의 시간당 환산 인원**입니다. 매시 30분 값은 그 시간대 예측값과 같고, 10분 동안의 인원이 아닙니다. 서버 `GET /api/v1/predictions/minutely`와 같은 규칙입니다.
- 1시간 단위 막대는 보간하지 않은 시간대 예측값입니다(막대 h시 = h시~h+1시).
- 경로 혼잡도의 역간 소요시간은 역 좌표 직선거리로 추정(구간 2~4분, 환승 4분)한 값이며 실제 열차 시각표가 아닙니다. 우측 그래프는 출발역부터 도착역까지 각 경유 역의 도착 시각 기준 혼잡도 추이와 평시 기준을 표시하며, 좌측 경유 역 목록과 양방향으로 선택이 연동됩니다.

### 3. 자연어 AUI

- 질문은 `POST /api/v1/chat`으로 보내며, 서버가 `skills/busan-metro/SKILL.md`와 현재 KST 달력·`model-info`를 주입해 선택한 모델(로컬 Ollama 또는 Gemini)을 호출합니다.
- 채팅 상단에서 모델을 고릅니다. 목록은 `GET /api/v1/chat/backends`로 받으며, 서버에 설정되지 않은 모델은 고를 수 없습니다. Gemini를 고르면 질문과 조회 결과가 Google 서버로 전송된다는 안내를 보여 줍니다.
- 모델 정기 갱신 중에는 로컬 Gemma만 `503 MODEL_UPDATING`으로 쉬고, Gemini는 계속 답합니다.
- 오른쪽 트레이스는 응답의 `tool_calls`(실제로 실행된 읽기 전용 도구 호출)를 그대로 표시합니다.
- [새 대화]는 `DELETE /api/v1/chat/{session_id}`로 서버 세션 이력을 지웁니다.
- 예시 질문은 Skill 검증 시나리오(`skills/busan-metro/references/scenarios.md`)에서 골랐습니다. 경로·출발 시각 추천처럼 Skill 도구 범위 밖의 질문은 대시보드에서 확인합니다.

## 공개 배포 (GitHub Pages + Tailscale Funnel)

```text
사용자 브라우저 ──► urban-mobility-lab.github.io/busan-metro-congestion/   (web/ 정적 파일, GitHub Actions 배포)
        │
        └─ API 호출 ─► https://<서버>.ts.net  ──(Tailscale Funnel)──► 127.0.0.1:8000 uvicorn (예측 API + Ollama Gemma)
```

### 최초 1회 설정

1. 저장소 **Settings → Pages → Build and deployment → Source**를 `GitHub Actions`로 지정합니다.
2. 저장소 변수에 API 공개 주소를 등록합니다.

   ```bash
   gh variable set WEBUI_API_ORIGIN --body "https://pc1.tail62e61d.ts.net"
   ```

3. GPU 서버에서 Funnel이 API 포트를 공개하는지 확인합니다 (`tailscale funnel status` → `/ proxy http://127.0.0.1:8000`).

`web/**`가 `main`에 반영되면 `.github/workflows/deploy-webui.yml`이 `web/assets/config.js`의 `apiOrigin`을 `WEBUI_API_ORIGIN`으로 바꿔 Pages에 배포합니다. 수동 재배포는 Actions 탭의 `Deploy WebUI (GitHub Pages)` → `Run workflow`입니다. API 서버 코드는 Pages로 배포되지 않으므로, API 변경이 `main`에 반영되면 서버에서 `git pull` 후 `systemctl --user restart busan-metro-api`로 재시작합니다.

### API 서버 환경 변수

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `BUSAN_METRO_CORS_ORIGINS` | `https://urban-mobility-lab.github.io` | 브라우저 호출을 허용할 출처(쉼표 구분). 빈 값이면 CORS 비활성 |
| `AUI_RATE_LIMIT_PER_MINUTE` | `6` | `POST /api/v1/chat` 클라이언트 IP별 분당 허용 횟수. `0`이면 제한 없음 |
| `AUI_RATE_LIMIT_EXEMPT` | (없음) | 제한에서 제외할 IP/CIDR(쉼표 구분). 발표용 기기 지정에 사용 |
| `BUSAN_METRO_MCP_TOKEN` | (없음) | 설정하면 원격 MCP `/mcp`를 엽니다(Bearer 토큰 필수, `docs/API_SPEC.md` 6장). 비어 있으면 열지 않음 |
| `BUSAN_METRO_MCP_RATE_LIMIT_PER_MINUTE` | `60` | `/mcp` 클라이언트 IP별 분당 요청 수. `0`이면 제한 없음 |
| `AUI_LLM_BACKEND` | `ollama` | 질문에 모델을 지정하지 않았을 때 쓸 백엔드(`ollama`, `gemini`) |
| `GEMINI_API_KEY` | (없음) | 설정하면 자연어 AUI에서 Gemini를 고를 수 있습니다. `.env`에 둘 수 있으며 커밋하지 않습니다 |
| `AUI_GEMINI_MODEL` | `gemini-3.8-flash` | Gemini 모델명 |
| `AUI_GEMINI_RATE_LIMIT_PER_MINUTE` | `10` | Gemini 서버 전체 분당 질문 수. `0`이면 제한 없음 |
| `AUI_GEMINI_DAILY_LIMIT` | `200` | Gemini 서버 전체 하루(24시간) 질문 수. `0`이면 제한 없음 |

초과 시 `429 RATE_LIMITED`와 `Retry-After` 헤더를 돌려주며, 화면은 남은 시간을 안내합니다. 조회 API(대시보드)는 제한하지 않습니다.

### 부스 발표 기간: 발표용 컴퓨터만 무제한

1. 발표용 컴퓨터에 Tailscale을 설치하고 같은 tailnet 계정으로 로그인합니다. tailnet 기기가 `*.ts.net` 주소로 접속하면 서버에는 공인 IP 대신 그 기기의 Tailscale IP(`100.x.y.z`)로 보입니다.
2. 발표용 컴퓨터의 Tailscale IP를 확인합니다 (`tailscale ip -4`).
3. 서버의 서비스 설정에 예외를 추가하고 재시작합니다.

   ```bash
   systemctl --user edit busan-metro-api
   # [Service]
   # Environment=AUI_RATE_LIMIT_EXEMPT=100.x.y.z
   systemctl --user restart busan-metro-api
   ```

4. 발표 기간이 끝나면 `systemctl --user revert busan-metro-api && systemctl --user restart busan-metro-api`로 예외를 제거합니다.

행사장 Wi-Fi를 함께 쓰는 관람객은 공인 IP로 들어오므로 예외 대상이 아닙니다.
