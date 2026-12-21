/*
 * Busan-MetroFlow WebUI
 * - 탭 1: 운영 KPI는 GET /api/v1/ops/status 실데이터, 파이프라인 수동 실행은 시연용 시뮬레이션(실제 구동 없음)
 * - 탭 2: GET /api/v1/predictions/network 사전 예측 결과(배치 추론 저장소)로 역사·경로 혼잡도 표시
 * - 탭 3: POST /api/v1/chat 로컬 LLM(Ollama Gemma) 또는 Gemini API + skills/busan-metro/SKILL.md 질의응답
 */
(function () {
  'use strict';

  const CONFIG = window.BUSAN_METRO_CONFIG || {};
  const API_ORIGIN = String(CONFIG.apiOrigin || '').replace(/\/+$/, '') || window.location.origin;
  const API_BASE = '/api/v1';
  const WEEKDAY_KO = ['', '월', '화', '수', '목', '금', '토', '일'];
  const SIM_SPEED = 1;

  /* =========================================================
     API CLIENT
     ========================================================= */
  class ApiRequestError extends Error {
    constructor(status, code, message) {
      super(message);
      this.status = status;
      this.code = code;
    }
  }

  async function apiFetch(path, { method = 'GET', params, body } = {}) {
    const url = new URL(API_ORIGIN + API_BASE + path);
    if (params) {
      Object.entries(params).forEach(([k, v]) => {
        if (Array.isArray(v)) v.forEach(x => url.searchParams.append(k, x));
        else if (v !== undefined && v !== null) url.searchParams.set(k, v);
      });
    }
    let resp;
    try {
      resp = await fetch(url, {
        method,
        headers: body ? { 'Content-Type': 'application/json' } : undefined,
        body: body ? JSON.stringify(body) : undefined,
      });
    } catch (err) {
      throw new ApiRequestError(0, 'NETWORK_ERROR', '예측 API 서버에 연결하지 못했습니다.');
    }
    let payload = null;
    try { payload = await resp.json(); } catch (err) { payload = null; }
    if (!resp.ok) {
      const code = (payload && payload.code) || 'HTTP_' + resp.status;
      const message = (payload && payload.message) || `요청이 실패했습니다 (HTTP ${resp.status}).`;
      throw new ApiRequestError(resp.status, code, message);
    }
    return payload;
  }

  /* =========================================================
     DATE HELPERS (KST)
     ========================================================= */
  const kstDateFmt = new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Seoul', year: 'numeric', month: '2-digit', day: '2-digit' });
  const kstDateTimeFmt = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Seoul', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23' });

  function todayKst() { return kstDateFmt.format(new Date()); }
  function addDays(dateStr, n) {
    const d = new Date(dateStr + 'T00:00:00Z');
    d.setUTCDate(d.getUTCDate() + n);
    return d.toISOString().slice(0, 10);
  }
  function fmtKstDateTime(value, withSeconds = false) {
    if (!value) return '-';
    const s = kstDateTimeFmt.format(new Date(value));
    return withSeconds ? s : s.slice(0, 16);
  }
  function nextKstRun(hour) {
    const now = new Date();
    const nowKst = kstDateTimeFmt.format(now);
    const today = nowKst.slice(0, 10);
    const curHour = Number(nowKst.slice(11, 13));
    const curMin = Number(nowKst.slice(14, 16));
    const day = (curHour > hour || (curHour === hour && curMin > 0)) ? addDays(today, 1) : today;
    return `${day} ${String(hour).padStart(2, '0')}:00`;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  /* =========================================================
     STATE
     ========================================================= */
  const state = {
    stations: [],
    stationById: new Map(),
    modelInfo: null,
    dates: [],
    dateByStr: new Map(),
    thresholds: null,
    network: new Map(),
  };

  function getLevel(pax) {
    const t = state.thresholds || { moderate: Infinity, caution: Infinity, crowded: Infinity };
    if (pax >= t.crowded) return { key: 'crowd', label: '혼잡', cls: 'lvl-crowd', color: '#ff7070' };
    if (pax >= t.caution) return { key: 'caut', label: '주의', cls: 'lvl-caut', color: '#ffca3a' };
    if (pax >= t.moderate) return { key: 'mod', label: '보통', cls: 'lvl-mod', color: '#64b5ff' };
    return { key: 'free', label: '여유', cls: 'lvl-free', color: '#38ef9d' };
  }

  function loadNetwork(dateStr) {
    if (!state.network.has(dateStr)) {
      const p = apiFetch('/predictions/network', { params: { date: dateStr } }).then(res => {
        state.thresholds = res.congestion_thresholds;
        const byId = new Map();
        res.stations.forEach(s => {
          byId.set(s.station_id, {
            pred: s.predicted_passengers.map(v => Math.max(0, Math.round(v))),
            base: s.baseline_passengers ? s.baseline_passengers.map(v => Math.max(0, Math.round(v))) : null,
          });
        });
        return { day: res, byId };
      });
      p.catch(() => state.network.delete(dateStr));
      state.network.set(dateStr, p);
    }
    return state.network.get(dateStr);
  }
  const loadedNetwork = new Map();
  async function ensureNetwork(dateStr) {
    const t0 = performance.now();
    const data = await loadNetwork(dateStr);
    loadedNetwork.set(dateStr, data);
    return Math.round(performance.now() - t0);
  }

  const ZERO24 = new Array(24).fill(0);
  function getStationSeries(dateStr, stationId) {
    const net = loadedNetwork.get(dateStr);
    const row = net && net.byId.get(Number(stationId));
    return row ? row.pred : ZERO24;
  }
  function getBaselineSeries(dateStr, stationId) {
    const net = loadedNetwork.get(dateStr);
    const row = net && net.byId.get(Number(stationId));
    return row ? row.base : null;
  }
  function getDateInfo(dateStr) {
    return state.dateByStr.get(dateStr) || null;
  }
  // 서버 far_date_notice(BUSAN_METRO_FAR_DATE_NOTICE_DAYS 기준)가 true인 날짜의 정확도 안내 배지
  function farDateBadge(dateStr) {
    const net = loadedNetwork.get(dateStr);
    if (!net || !net.day.far_date_notice) return '';
    return `<span class="badge amber" style="margin-left:6px" title="예측 생성일로부터 ${net.day.lead_days}일 뒤의 예측이라 가까운 날짜보다 정확도가 낮을 수 있습니다">전년 실적 기반 · ${net.day.lead_days}일 뒤 예측</span>`;
  }

  // Fritsch-Carlson 단조 3차 Hermite(PCHIP) 보간 (서버 api/interpolation.py와 같은 규칙)
  // 시간대 h(h시~h+1시 합계)를 구간 중앙 h:30에 두므로 매시 30분 값은 그 시간대 예측값과 같다.
  // 보간값은 그 시각 무렵의 시간당 환산 인원이며, 00:00~00:59는 운행일의 24시간대(익일 00~01시)로 본다.
  const _pchipSlopeCache = new WeakMap();
  function _getPchipSlopes(y) {
    let m = _pchipSlopeCache.get(y);
    if (m) return m;
    const n = y.length;
    const d = new Array(n - 1);
    for (let i = 0; i < n - 1; i++) d[i] = y[i + 1] - y[i];
    m = new Array(n).fill(0);
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for (let i = 1; i < n - 1; i++) {
      m[i] = d[i - 1] * d[i] <= 0 ? 0 : (2 * d[i - 1] * d[i]) / (d[i - 1] + d[i]);
    }
    _pchipSlopeCache.set(y, m);
    return m;
  }
  const PCHIP_FIRST_KNOT_MINS = 90;
  function evalPchipAtMins(series24, totalMins) {
    const wrapped = ((totalMins % 1440) + 1440) % 1440;
    const mins = wrapped < 60 ? wrapped + 1440 : wrapped;
    const x = Math.max(0, Math.min(23, (mins - PCHIP_FIRST_KNOT_MINS) / 60));
    const i = Math.min(22, Math.floor(x));
    const t = x - i;
    if (t === 0) return Math.max(0, Math.round(series24[i]));
    const m = _getPchipSlopes(series24);
    const t2 = t * t, t3 = t2 * t;
    const val = (2 * t3 - 3 * t2 + 1) * series24[i] + (t3 - 2 * t2 + t) * m[i]
      + (-2 * t3 + 3 * t2) * series24[i + 1] + (t3 - t2) * m[i + 1];
    return Math.max(0, Math.round(val));
  }
  function getSmoothPax(dateStr, stationId, totalMins) {
    return evalPchipAtMins(getStationSeries(dateStr, stationId), totalMins);
  }
  function getSmoothBaseline(dateStr, stationId, totalMins) {
    const base = getBaselineSeries(dateStr, stationId);
    return base ? evalPchipAtMins(base, totalMins) : null;
  }

  function fmtTime(totalMins) {
    const wrapped = ((totalMins % 1440) + 1440) % 1440;
    return `${String(Math.floor(wrapped / 60)).padStart(2, '0')}:${String(wrapped % 60).padStart(2, '0')}`;
  }
  function hourBucketFromMins(totalMins) {
    const h = Math.floor((((totalMins % 1440) + 1440) % 1440) / 60);
    return h === 0 ? 24 : h;
  }
  function formatHourRange(h) {
    if (h === 24) return '00~01시+1';
    return `${String(h).padStart(2, '0')}~${String(h + 1).padStart(2, '0')}시`;
  }

  /* =========================================================
     ROUTE GRAPH (역 좌표 기반 구간 소요시간 추정 + 동일 역명 환승)
     ========================================================= */
  const adj = new Map();
  function haversineKm(lat1, lng1, lat2, lng2) {
    const r = 6371.0, rad = Math.PI / 180;
    const dp = (lat2 - lat1) * rad, dl = (lng2 - lng1) * rad;
    const a = Math.sin(dp / 2) ** 2 + Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dl / 2) ** 2;
    return 2 * r * Math.asin(Math.sqrt(a));
  }
  function addEdge(a, b, mins, isTransfer) {
    if (!adj.has(a)) adj.set(a, []);
    adj.get(a).push({ to: b, mins, isTransfer });
  }
  function buildRouteGraph(stations) {
    adj.clear();
    [1, 2, 3, 4].forEach(line => {
      const ids = stations.filter(s => s.line === line).sort((a, b) => a.id - b.id);
      for (let i = 0; i < ids.length - 1; i++) {
        const a = ids[i], b = ids[i + 1];
        // 평균 표정속도 약 33km/h + 정차시간 (최소 2분, 최대 4분)
        const mins = Math.max(2, Math.min(4, Math.round(haversineKm(a.lat, a.lng, b.lat, b.lng) / 0.55 + 0.7)));
        addEdge(a.id, b.id, mins, false);
        addEdge(b.id, a.id, mins, false);
      }
    });
    const byName = new Map();
    stations.forEach(s => { if (!byName.has(s.name)) byName.set(s.name, []); byName.get(s.name).push(s.id); });
    byName.forEach(ids => {
      for (let i = 0; i < ids.length; i++) {
        for (let j = i + 1; j < ids.length; j++) {
          addEdge(ids[i], ids[j], 4, true);
          addEdge(ids[j], ids[i], 4, true);
        }
      }
    });
  }

  function findShortestRoute(originId, destId) {
    if (originId === destId) return [{ id: originId, offsetMins: 0, segMins: 0, isTransfer: false }];
    const dist = new Map([[originId, 0]]);
    const prev = new Map();
    const visited = new Set();
    const pq = [{ id: originId, d: 0 }];
    while (pq.length) {
      pq.sort((x, y) => x.d - y.d);
      const cur = pq.shift();
      if (visited.has(cur.id)) continue;
      visited.add(cur.id);
      if (cur.id === destId) break;
      for (const e of (adj.get(cur.id) || [])) {
        const nd = cur.d + e.mins;
        if (nd < (dist.get(e.to) ?? Infinity)) {
          dist.set(e.to, nd);
          prev.set(e.to, { from: cur.id, segMins: e.mins, isTransfer: e.isTransfer });
          pq.push({ id: e.to, d: nd });
        }
      }
    }
    const path = [];
    let curr = destId;
    while (curr !== undefined) {
      const p = prev.get(curr);
      path.push({ id: curr, offsetMins: dist.get(curr) ?? 0, segMins: p ? p.segMins : 0, isTransfer: p ? p.isTransfer : false });
      curr = p ? p.from : undefined;
    }
    return path.reverse();
  }

  function evaluateRouteWithOffsets(originId, destId, dateStr, departTimeStr) {
    const [hh, mm] = departTimeStr.split(':').map(Number);
    const startMins = hh * 60 + mm;
    const rawPath = findShortestRoute(originId, destId);
    const baseHour = hourBucketFromMins(startMins);
    const stops = rawPath.map(step => {
      const st = state.stationById.get(step.id);
      const arrMins = startMins + step.offsetMins;
      const slotMins = Math.round(arrMins / 10) * 10;
      const hBucket = hourBucketFromMins(arrMins);
      const pax = getSmoothPax(dateStr, step.id, slotMins);
      const basePax = getSmoothBaseline(dateStr, step.id, slotMins);
      return {
        station_id: step.id,
        station_name: st.name,
        line_num: st.line,
        offset_min: step.offsetMins,
        arrival_mins: arrMins,
        slot_mins: slotMins,
        arrival_time: fmtTime(arrMins),
        slot_time: fmtTime(slotMins),
        hour_bucket: hBucket,
        hour_shifted: hBucket !== baseHour,
        is_transfer: step.isTransfer,
        predicted_passengers: pax,
        baseline_passengers: basePax,
        level: getLevel(pax),
      };
    });
    const totalMins = stops[stops.length - 1].offset_min;
    const avgPax = Math.round(stops.reduce((a, s) => a + s.predicted_passengers, 0) / stops.length);
    const peakStop = stops.reduce((b, s) => s.predicted_passengers > b.predicted_passengers ? s : b, stops[0]);
    const transfers = stops.filter(s => s.is_transfer).map(s => s.station_name);
    return { stops, totalMins, avgPax, peakStop, transfers, startMins, departTimeStr, dateStr };
  }

  /* =========================================================
     TAB & SUBMODE SWITCHING
     ========================================================= */
  const tabBtns = [...document.querySelectorAll('.tab-btn')];
  const views = {
    mlops: document.getElementById('view-mlops'),
    dashboard: document.getElementById('view-dashboard'),
    aui: document.getElementById('view-aui'),
  };
  function switchTab(name) {
    tabBtns.forEach(b => b.classList.toggle('active', b.dataset.tab === name));
    Object.entries(views).forEach(([k, el]) => el.classList.toggle('active', k === name));
    window.dispatchEvent(new Event('resize'));
  }
  tabBtns.forEach(b => b.addEventListener('click', () => switchTab(b.dataset.tab)));

  const subBtns = [...document.querySelectorAll('.submode-btn')];
  subBtns.forEach(b => {
    b.addEventListener('click', () => {
      const target = b.dataset.sub;
      subBtns.forEach(x => x.classList.toggle('active', x === b));
      document.getElementById('subview-simple').classList.toggle('active', target === 'simple');
      document.getElementById('subview-route').classList.toggle('active', target === 'route');
    });
  });

  const toggleFs = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  addEventListener('keydown', e => {
    if (document.activeElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
    if (e.key === '1') switchTab('mlops');
    else if (e.key === '2') switchTab('dashboard');
    else if (e.key === '3') switchTab('aui');
    else if (e.key === 'f' || e.key === 'F') toggleFs();
  });

  function setServicePill(kind, text) {
    const pill = document.getElementById('service-pill');
    pill.classList.remove('warn', 'err');
    if (kind !== 'ok') pill.classList.add(kind);
    document.getElementById('service-text').textContent = text;
  }

  /* =========================================================
     TAB 1: AUTONOMOUS MLOPS CONSOLE
     - KPI 카드: 실제 운영 산출물(GET /api/v1/ops/status)
     - 수동 실행: 시연용 시뮬레이션 (실제 수집·학습·추론 구동 없음)
     ========================================================= */
  const termBody = document.getElementById('term-body');
  const termElapsed = document.getElementById('term-elapsed');
  const agentThought = document.getElementById('agent-thought-text');
  let mlopsRunning = false;
  const opsView = { modelVersion: '-', rmse: null };

  function nowTs() {
    return fmtKstDateTime(new Date(), true).slice(11);
  }

  function appendLog(tag, text, cls = '') {
    const div = document.createElement('div');
    div.innerHTML = `<span class="log-ts">[${nowTs()}]</span> <span class="${cls}">${escapeHtml(tag)}</span> ${escapeHtml(text)}`;
    termBody.appendChild(div);
    termBody.scrollTop = termBody.scrollHeight;
  }

  const RUN_STATUS_BADGE = {
    normal: ['green', '정상'],
    success: ['green', '정상'],
    degraded: ['amber', '주의'],
    blocked: ['red', '차단'],
  };

  function renderOpsStatus(ops) {
    const model = ops.model;
    if (model) {
      opsView.modelVersion = model.model_version || '-';
      document.getElementById('kpi-model-ver').textContent = opsView.modelVersion;
      const tier = model.primary_tier ? model.primary_tier.replace('tier', 'Tier ') : '-';
      const range = model.train_date_from && model.train_date_to ? `학습 ${model.train_date_from} ~ ${model.train_date_to}` : '';
      document.getElementById('kpi-model-sub').textContent = [tier, range].filter(Boolean).join(' · ');
      const m = model.metrics;
      if (m && typeof m.rmse === 'number') {
        opsView.rmse = m.rmse;
        document.getElementById('kpi-rmse').textContent = m.rmse.toFixed(2);
        const parts = [];
        if (typeof m.mae === 'number') parts.push(`MAE ${m.mae.toFixed(2)}`);
        if (typeof m.peak_mae === 'number') parts.push(`Peak MAE ${m.peak_mae.toFixed(2)}`);
        if (typeof m.r2 === 'number') parts.push(`R² ${m.r2.toFixed(4)}`);
        document.getElementById('kpi-rmse-sub').textContent = parts.join(' · ') + ' (홀드아웃 검증)';
      }
    } else {
      document.getElementById('kpi-model-sub').textContent = '활성 모델 산출물이 없습니다';
      document.getElementById('kpi-rmse-sub').textContent = '평가 지표 파일이 없습니다';
    }

    const sync = ops.last_runs.find(r => r.workflow === 'sync_and_train');
    const syncBadge = document.getElementById('kpi-sync-badge');
    if (sync) {
      document.getElementById('kpi-sync-time').textContent = fmtKstDateTime(sync.executed_at);
      const [cls, label] = RUN_STATUS_BADGE[sync.ops_state || sync.status] || ['slate', sync.status || '-'];
      syncBadge.className = `badge ${cls}`;
      syncBadge.textContent = label;
      document.getElementById('kpi-sync-sub').textContent = `sync-and-train · ${sync.action || sync.status || '-'}`;
    } else {
      syncBadge.textContent = '기록 없음';
      document.getElementById('kpi-sync-sub').textContent = '운영 실행 기록이 아직 없습니다';
    }
    document.getElementById('kpi-next-sync').textContent = nextKstRun(1);

    appendLog('[SYSTEM]', `운영 상태 조회 완료 (활성 모델: ${opsView.modelVersion})`, 'log-ok');
    ops.last_runs.forEach(run => {
      const label = run.workflow === 'batch_predict' ? 'batch-predict' : 'sync-and-train';
      const cls = (run.ops_state === 'blocked' || run.status === 'blocked') ? 'log-warn' : 'log-ok';
      appendLog('[OPS]', `최근 ${label} 실행 ${fmtKstDateTime(run.executed_at)} KST · ${run.status || '-'} (${run.action || '-'})`, cls);
    });
    agentThought.innerHTML = ops.training_in_progress
      ? '<b>AI Agent 상태:</b> 정기 학습이 진행 중입니다(GPU 학습 락 활성). 자연어 AUI는 학습 종료 후 응답합니다.'
      : '<b>AI Agent 상태:</b> 정기 스케줄 대기 중입니다. [파이프라인 수동 실행]은 실제 구동 없이 사이클 흐름만 재현합니다.';
  }

  function setModelState(key, st, label) {
    const el = document.getElementById(`m-${key}`);
    el.classList.remove('running', 'done', 'skip');
    if (st === 'running' || st === 'done' || st === 'skip') el.classList.add(st);
    document.getElementById(`ms-${key}`).textContent = label;
  }

  function resetMlopsUI() {
    [1, 2, 3].forEach(n => {
      const card = document.getElementById(`stage-${n}`);
      card.classList.remove('running', 'done', 'hold');
      const b = document.getElementById(`st${n}-badge`);
      b.className = 'badge slate'; b.textContent = '대기';
      document.getElementById(`st${n}-bar`).style.width = '0%';
    });
    ['sub', 'kasi', 'rf', 'lgb', 'ens'].forEach(k => setModelState(k, 'idle', '대기'));
    document.getElementById('st1-status').textContent = '대기 중';
    document.getElementById('st2-status').textContent = '대기 중';
    document.getElementById('st3-status').textContent = '대기 중';
  }

  async function runMlopsSimulation() {
    if (mlopsRunning) return;
    mlopsRunning = true;
    const wait = ms => sleep(ms / SIM_SPEED);
    document.getElementById('btn-run-mlops').disabled = true;
    resetMlopsUI();

    const startT = performance.now();
    const timerId = setInterval(() => {
      termElapsed.textContent = `SIM ${((performance.now() - startT) / 1000).toFixed(1)}s`;
    }, 100);

    const champion = opsView.modelVersion;
    const champRmse = opsView.rmse;
    appendLog('[SIM]', '시연용 시뮬레이션 시작 - 실제 수집·학습·배치 추론은 구동하지 않습니다', 'log-warn');
    agentThought.innerHTML = '<b>AI Agent 상태 (시뮬레이션):</b> 원천 공공데이터 최신 반영 여부를 확인합니다.';

    // Stage 1
    const st1 = document.getElementById('stage-1');
    const st1b = document.getElementById('st1-badge');
    const st1bar = document.getElementById('st1-bar');
    const st1s = document.getElementById('st1-status');
    st1.classList.add('running');
    st1b.className = 'badge amber'; st1b.textContent = '확인 중';
    st1bar.style.width = '25%';
    st1s.textContent = '시간대별 지하철 승하차 인원 최신 여부 조회 중...';
    setModelState('sub', 'running', '확인 중...');
    appendLog('$', 'uv run python scripts/run_ops_pipeline.py --json-summary sync-and-train', 'log-cmd');
    await wait(900);

    st1bar.style.width = '60%';
    setModelState('sub', 'skip', '신규 없음 (생략)');
    appendLog('[OPENAPI]', '부산교통공사 시간대별 승하차 원천 데이터 일치 - 신규 갱신 없음 (0건)', 'log-warn');
    st1s.textContent = 'KASI 특일 정보 최신 여부 조회 중...';
    setModelState('kasi', 'running', '확인 중...');
    await wait(800);

    st1bar.style.width = '100%';
    setModelState('kasi', 'skip', '신규 없음 (생략)');
    appendLog('[OPENAPI]', 'KASI 특일 정보 마스터 일치 - 신규 갱신 없음 (0건)', 'log-warn');
    appendLog('[SKIP]', '추가 수집·전처리 생략 -> 기존 운영 피처 유지 후 재학습 단계로 전환', 'log-agent');
    st1.classList.remove('running'); st1.classList.add('hold');
    st1b.className = 'badge amber'; st1b.textContent = '신규 없음 (생략)';
    st1s.textContent = '신규 갱신 데이터 없음 · 수집 생략 후 재학습 단계로 이동';
    await wait(900);

    // Stage 2
    const st2 = document.getElementById('stage-2');
    const st2b = document.getElementById('st2-badge');
    const st2bar = document.getElementById('st2-bar');
    const st2s = document.getElementById('st2-status');
    st2.classList.add('running');
    st2b.className = 'badge purple'; st2b.textContent = '학습 중 (0/2 완료)';
    st2bar.style.width = '4%';
    st2s.textContent = '개별 모델 순차 재학습 진행 중...';
    agentThought.innerHTML = '<b>AI Agent 상태 (시뮬레이션):</b> 2종 개별 모델(LightGBM, RandomForest) 순차 재학습을 진행 중입니다.';
    appendLog('[GPU]', 'artifacts/.gpu.lock 획득 · Ollama 모델 VRAM 언로드 (keep_alive=0)', 'log-agent');
    await wait(6000);

    setModelState('lgb', 'running', '학습 중...');
    appendLog('[LGBM]', '시계열 분할 완료 (Tier 0 달력·평균 / Tier 1b 같은 요일 1년 전 실적)', 'log-agent');
    await wait(16000);
    st2bar.style.width = '8%';
    appendLog('[LGBM]', 'LightGBM 학습 시작 (Optuna 최적 하이퍼파라미터)...', 'log-agent');
    await wait(36000);
    st2bar.style.width = '14%';
    appendLog('[LGBM]', 'Boosting iteration [100/300]...', 'log-agent');
    await wait(38000);
    st2bar.style.width = '20%';
    appendLog('[LGBM]', 'Boosting iteration [200/300]...', 'log-agent');
    await wait(38000);
    st2bar.style.width = '25%';
    appendLog('[LGBM]', 'Boosting iteration [300/300]...', 'log-agent');
    await wait(36000);
    appendLog('[LGBM]', 'LightGBM 학습 완료', 'log-ok');
    setModelState('lgb', 'done', '학습 완료');
    st2bar.style.width = '28%';
    st2b.textContent = '학습 중 (1/2 완료)';

    setModelState('rf', 'running', '학습 중...');
    appendLog('[RF]', 'SafeRandomForestRegressor 학습 시작...', 'log-agent');
    await wait(45000);
    st2bar.style.width = '36%';
    appendLog('[RF]', 'Building decision trees [20/60]...', 'log-agent');
    await wait(48000);
    st2bar.style.width = '44%';
    appendLog('[RF]', 'Building decision trees [40/60]...', 'log-agent');
    await wait(48000);
    st2bar.style.width = '51%';
    appendLog('[RF]', 'Building decision trees [60/60] 완료 · 검증셋 추론 중...', 'log-agent');
    await wait(24000);
    appendLog('[RF]', 'RandomForest 학습·검증 완료', 'log-ok');
    setModelState('rf', 'done', '학습 완료');
    st2bar.style.width = '86%';
    st2b.textContent = '앙상블 검증 중 (2/2)';

    setModelState('ens', 'running', '검증 중...');
    appendLog('[VALID]', `앙상블 가중치 최적화 및 운영 Champion(${champion}) 대비 승격 게이트 진단 중...`, 'log-agent');
    await wait(48000);
    st2bar.style.width = '95%';
    await wait(42000);
    st2bar.style.width = '100%';
    setModelState('ens', 'done', '기존 유지');
    const champRmseText = typeof champRmse === 'number' ? ` (RMSE ${champRmse.toFixed(2)})` : '';
    appendLog('[GATE]', `시뮬레이션 판정: Champion${champRmseText} 유지 - 실제 체크포인트는 변경되지 않음`, 'log-warn');
    st2.classList.remove('running'); st2.classList.add('hold');
    st2b.className = 'badge amber'; st2b.textContent = '기존 유지';
    st2s.textContent = `운영 Champion(${champion}) 유지`;
    await wait(800);

    // Stage 3
    const st3 = document.getElementById('stage-3');
    const st3b = document.getElementById('st3-badge');
    const st3bar = document.getElementById('st3-bar');
    const st3s = document.getElementById('st3-status');
    st3.classList.add('running');
    st3b.className = 'badge navy'; st3b.textContent = '갱신 중';
    st3bar.style.width = '45%';
    st3s.textContent = '확정 모델 기반 사전 예측 생성 흐름 재현 중...';
    agentThought.innerHTML = '<b>AI Agent 상태 (시뮬레이션):</b> 확정된 운영 모델로 사전 예측을 갱신하는 흐름을 재현합니다.';
    appendLog('$', 'uv run python scripts/run_ops_pipeline.py --json-summary batch-predict --tier auto', 'log-cmd');
    await wait(900);

    st3bar.style.width = '100%';
    appendLog('[SIM]', '사전 예측 저장소(predictions.parquet) 원자적 교체 단계 재현 - 실제 파일은 변경되지 않음', 'log-warn');
    appendLog('[DONE]', '시뮬레이션 종료 - 운영 모델·예측 저장소·KPI는 실제 운영 값 그대로입니다', 'log-ok');
    st3.classList.remove('running'); st3.classList.add('done');
    st3b.className = 'badge green'; st3b.textContent = '완료 (시뮬레이션)';
    st3s.textContent = '사전 예측 갱신 흐름 재현 완료';

    agentThought.innerHTML = `<b>AI Agent 보고 (시뮬레이션):</b> 사이클 흐름 재현을 마쳤습니다. 실제 운영 모델(${escapeHtml(champion)})과 예측 저장소는 변경되지 않았습니다.`;

    clearInterval(timerId);
    termElapsed.textContent = `SIM DONE ${((performance.now() - startT) / 1000).toFixed(1)}s`;
    document.getElementById('btn-run-mlops').disabled = false;
    mlopsRunning = false;
  }

  document.getElementById('btn-run-mlops').addEventListener('click', runMlopsSimulation);

  /* =========================================================
     SHARED PICKERS & CANVAS CHART
     ========================================================= */
  function getDateColorClass(d) {
    if (!d) return 'date-wk';
    if (d.is_holiday || d.weekday === '일') return 'date-hol';
    if (d.weekday === '토') return 'date-sat';
    return 'date-wk';
  }
  function formatCalendarDate(d) {
    if (!d) return '';
    return `${d.date.slice(5).replace('-', '/')} (${d.weekday})${d.is_holiday ? ' 공휴일' : ''}`;
  }
  // 예측 가능 기간(model-info available_from~available_to) 전체를 고르는 월 단위 달력
  function findQuickDate(kind) {
    const tomorrow = addDays(todayKst(), 1);
    const pool = state.dates.filter(d => d.date >= tomorrow);
    if (kind === 'today') return state.dates[0] || null;
    if (kind === 'weekend') return pool.find(d => d.is_weekend) || null;
    if (kind === 'holiday') return pool.find(d => d.is_holiday) || null;
    return null;
  }
  const QUICK_DATES = [['today', '가장 가까운 날'], ['weekend', '다음 주말'], ['holiday', '다음 공휴일']];

  function initDatePicker(pickerId, hiddenInput, onChange) {
    const root = document.getElementById(pickerId);
    const trig = root.querySelector('.stn-trigger');
    const menu = root.querySelector('.stn-menu');
    menu.innerHTML = `
      <div class="cal-head">
        <button type="button" class="cal-nav" data-step="-1" aria-label="이전 달">◀</button>
        <span class="cal-title"></span>
        <button type="button" class="cal-nav" data-step="1" aria-label="다음 달">▶</button>
      </div>
      <div class="cal-grid"></div>
      <div class="cal-quick">${QUICK_DATES.map(([k, label]) => `<button type="button" class="cal-quick-btn" data-kind="${k}">${label}</button>`).join('')}</div>
      <div class="cal-range"></div>`;
    const titleEl = menu.querySelector('.cal-title');
    const gridEl = menu.querySelector('.cal-grid');
    const prevBtn = menu.querySelector('.cal-nav[data-step="-1"]');
    const nextBtn = menu.querySelector('.cal-nav[data-step="1"]');
    let viewMonth = '';

    function firstMonth() { return state.dates.length ? state.dates[0].date.slice(0, 7) : ''; }
    function lastMonth() { return state.dates.length ? state.dates[state.dates.length - 1].date.slice(0, 7) : ''; }
    function shiftMonth(ym, step) {
      const d = new Date(ym + '-01T00:00:00Z');
      d.setUTCMonth(d.getUTCMonth() + step);
      return d.toISOString().slice(0, 7);
    }
    function select(dateStr) {
      hiddenInput.value = dateStr;
      renderTrigger();
      root.classList.remove('open');
      onChange();
    }
    function renderTrigger() {
      const d = getDateInfo(hiddenInput.value) || state.dates[0];
      trig.innerHTML = `<span class="${getDateColorClass(d)}" style="font-weight:800">${formatCalendarDate(d)}</span><span class="stn-caret">▼</span>`;
    }
    function renderMonth() {
      const cur = hiddenInput.value;
      const [y, m] = viewMonth.split('-').map(Number);
      titleEl.textContent = `${y}년 ${m}월`;
      prevBtn.disabled = viewMonth <= firstMonth();
      nextBtn.disabled = viewMonth >= lastMonth();
      const firstDow = new Date(Date.UTC(y, m - 1, 1)).getUTCDay();
      const daysInMonth = new Date(Date.UTC(y, m, 0)).getUTCDate();
      const cells = ['일', '월', '화', '수', '목', '금', '토'].map((w, i) =>
        `<span class="cal-dow${i === 0 ? ' date-hol' : (i === 6 ? ' date-sat' : '')}">${w}</span>`);
      for (let i = 0; i < firstDow; i++) cells.push('<span class="cal-day empty"></span>');
      for (let day = 1; day <= daysInMonth; day++) {
        const dateStr = `${viewMonth}-${String(day).padStart(2, '0')}`;
        const info = getDateInfo(dateStr);
        if (!info) {
          cells.push(`<span class="cal-day disabled">${day}</span>`);
          continue;
        }
        const title = `${formatCalendarDate(info)}${info.is_holiday ? '' : ' ' + info.type}`;
        cells.push(`<button type="button" class="cal-day ${getDateColorClass(info)}${dateStr === cur ? ' selected' : ''}" data-date="${dateStr}" title="${title}">${day}</button>`);
      }
      gridEl.innerHTML = cells.join('');
      gridEl.querySelectorAll('button.cal-day').forEach(btn => {
        btn.addEventListener('click', () => select(btn.dataset.date));
      });
    }
    menu.querySelectorAll('.cal-nav').forEach(btn => {
      btn.addEventListener('click', () => {
        viewMonth = shiftMonth(viewMonth, Number(btn.dataset.step));
        renderMonth();
      });
    });
    menu.querySelectorAll('.cal-quick-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const d = findQuickDate(btn.dataset.kind);
        if (d) select(d.date);
      });
    });
    trig.addEventListener('click', e => {
      e.stopPropagation();
      const wasOpen = root.classList.contains('open');
      document.querySelectorAll('.stn-picker.open').forEach(p => p.classList.remove('open'));
      if (!wasOpen) {
        root.classList.add('open');
        viewMonth = (hiddenInput.value || state.dates[0].date).slice(0, 7);
        menu.querySelector('.cal-range').textContent = state.dates.length
          ? `예측 가능: ${state.dates[0].date} ~ ${state.dates[state.dates.length - 1].date}`
          : '';
        menu.querySelectorAll('.cal-quick-btn').forEach(btn => { btn.disabled = !findQuickDate(btn.dataset.kind); });
        renderMonth();
      }
    });
    menu.addEventListener('click', e => e.stopPropagation());
    return { sync: renderTrigger };
  }

  function initStationPicker(pickerId, hiddenInput, onChange) {
    const root = document.getElementById(pickerId);
    const trig = root.querySelector('.stn-trigger');
    const menu = root.querySelector('.stn-menu');
    let lineFilter = 0;

    menu.innerHTML = `
      <div class="stn-menu-head">
        <input type="text" class="stn-search" placeholder="역명 검색...">
        <div class="stn-line-tabs">
          <button type="button" class="stn-ltab active" data-l="0">전체</button>
          <button type="button" class="stn-ltab" data-l="1"><span class="line-dot l1" style="width:15px;height:15px;font-size:9.5px">1</span></button>
          <button type="button" class="stn-ltab" data-l="2"><span class="line-dot l2" style="width:15px;height:15px;font-size:9.5px">2</span></button>
          <button type="button" class="stn-ltab" data-l="3"><span class="line-dot l3" style="width:15px;height:15px;font-size:9.5px">3</span></button>
          <button type="button" class="stn-ltab" data-l="4"><span class="line-dot l4" style="width:15px;height:15px;font-size:9.5px">4</span></button>
        </div>
      </div>
      <div class="stn-menu-list"></div>
    `;
    const searchEl = menu.querySelector('.stn-search');
    const listEl = menu.querySelector('.stn-menu-list');

    function renderTrigger() {
      const st = state.stationById.get(Number(hiddenInput.value));
      if (!st) return;
      trig.innerHTML = `<span class="line-dot l${st.line}" style="width:20px;height:20px;font-size:10.5px">${st.line}</span><span>${escapeHtml(st.name)}</span><span class="stn-caret">▼</span>`;
    }
    function renderList() {
      const q = searchEl.value.trim();
      const curId = Number(hiddenInput.value);
      const filtered = state.stations.filter(s => (!lineFilter || s.line === lineFilter) && (!q || s.name.includes(q)));
      listEl.innerHTML = filtered.map(s => `
        <div class="stn-opt${s.id === curId ? ' selected' : ''}" data-id="${s.id}">
          <span class="line-dot l${s.line}" style="width:20px;height:20px;font-size:10.5px">${s.line}</span>
          <span>${escapeHtml(s.name)}</span>
        </div>`).join('');
      listEl.querySelectorAll('.stn-opt').forEach(opt => {
        opt.addEventListener('click', () => {
          hiddenInput.value = opt.dataset.id;
          renderTrigger();
          root.classList.remove('open');
          onChange();
        });
      });
    }
    trig.addEventListener('click', e => {
      e.stopPropagation();
      const wasOpen = root.classList.contains('open');
      document.querySelectorAll('.stn-picker.open').forEach(p => p.classList.remove('open'));
      if (!wasOpen) {
        root.classList.add('open');
        searchEl.value = '';
        renderList();
        setTimeout(() => searchEl.focus(), 10);
      }
    });
    menu.addEventListener('click', e => e.stopPropagation());
    searchEl.addEventListener('input', renderList);
    menu.querySelectorAll('.stn-ltab').forEach(tab => {
      tab.addEventListener('click', () => {
        lineFilter = Number(tab.dataset.l);
        menu.querySelectorAll('.stn-ltab').forEach(t => t.classList.toggle('active', t === tab));
        renderList();
      });
    });
    return { sync: renderTrigger };
  }

  // iOS Safari는 버튼이 아닌 빈 영역 탭에 click을 보내지 않으므로 pointerdown으로도 바깥 탭을 감지한다.
  const closeOpenPickers = e => {
    if (e.target instanceof Element && e.target.closest('.stn-picker')) return;
    document.querySelectorAll('.stn-picker.open').forEach(p => p.classList.remove('open'));
  };
  document.addEventListener('click', closeOpenPickers);
  document.addEventListener('pointerdown', closeOpenPickers);

  // 고해상도 Canvas 막대 차트 (균일 막대 폭·간격, 기준 막대 오버레이, 고정 핀 + 호버 가이드)
  const _canvasState = new WeakMap();
  function renderCrispBarCanvas(container, cfg) {
    let st = _canvasState.get(container);
    if (!st) {
      const canvas = document.createElement('canvas');
      canvas.className = 'chart-canvas';
      container.innerHTML = '';
      container.appendChild(canvas);
      st = { canvas, cfg, hoverIdx: -1 };
      _canvasState.set(container, st);
      // 포인터 이벤트: 마우스는 이동 시, 터치(iPad 등)는 탭한 위치에 안내선을 표시한다.
      // 터치 세로 드래그는 페이지 스크롤로 넘기기 위해 touch-action을 막지 않는다.
      const onPointer = e => {
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const { startX, stepPx, count } = st.geom || {};
        if (!count || mx < startX || mx >= startX + stepPx * count) {
          if (st.hoverIdx !== -1) { st.hoverIdx = -1; drawCanvas(st); }
          return;
        }
        const idx = Math.max(0, Math.min(count - 1, Math.floor((mx - startX) / stepPx)));
        if (idx !== st.hoverIdx) { st.hoverIdx = idx; drawCanvas(st); }
      };
      canvas.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') onPointer(e); });
      canvas.addEventListener('pointerdown', onPointer);
      canvas.addEventListener('pointerleave', e => {
        if (e.pointerType === 'mouse' && st.hoverIdx !== -1) { st.hoverIdx = -1; drawCanvas(st); }
      });
      new ResizeObserver(() => drawCanvas(st)).observe(container);
    }
    st.cfg = cfg;
    drawCanvas(st);
  }

  function drawPill(ctx, cx, topY, text, bg, canvasW) {
    ctx.save();
    ctx.font = '700 11px "JetBrains Mono", Consolas, monospace';
    const pw = ctx.measureText(text).width + 14, ph = 20;
    const x = Math.max(4, Math.min(canvasW - pw - 4, cx - pw / 2));
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.roundRect(x, topY, pw, ph, 5);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x + pw / 2, topY + ph / 2 + 0.5);
    ctx.restore();
  }

  function drawCanvas(st) {
    const { canvas, cfg, hoverIdx } = st;
    if (!cfg) return;
    const W = canvas.parentElement.clientWidth;
    const H = canvas.parentElement.clientHeight;
    if (W < 40 || H < 40) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);

    const padL = cfg.showYAxis ? 54 : 12;
    const padR = 14, padT = 58, padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const baseY = padT + plotH;
    const slots = cfg.slots;
    const count = slots.length;

    const stepPx = Math.max(3, Math.floor(plotW / count));
    let barW = count > 40
      ? Math.max(2, (stepPx - Math.max(1, Math.round(stepPx * 0.22))) & ~1)
      : Math.max(8, Math.round(stepPx * 0.64) & ~1);
    if (barW >= stepPx) barW = Math.max(2, (stepPx - 1) & ~1);
    const startX = Math.floor(padL + (plotW - stepPx * count) / 2);
    const cellOffset = Math.floor((stepPx - barW) / 2);
    st.geom = { startX, stepPx, count };

    const rawMax = Math.max(...slots.map(s => Math.max(s.pax, s.base ?? 0)), 100);
    const step = rawMax <= 1000 ? 250 : (rawMax <= 2500 ? 500 : (rawMax <= 5000 ? 1000 : 2000));
    const yMax = Math.ceil(rawMax / step) * step;

    ctx.save();
    for (let k = 0; k <= 4; k++) {
      const frac = k / 4;
      const y = Math.round(padT + plotH * (1 - frac)) + 0.5;
      ctx.strokeStyle = k === 0 ? '#cbd5e1' : '#e2e8f0';
      ctx.lineWidth = 1;
      ctx.setLineDash(k === 0 ? [] : [4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      if (cfg.showYAxis) {
        ctx.fillStyle = '#64748b';
        ctx.font = '700 11px Pretendard, sans-serif';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(Math.round(yMax * frac).toLocaleString(), padL - 8, y);
      }
    }
    ctx.restore();

    const radius = count > 40 ? 1.5 : 5;
    const barLeft = i => startX + i * stepPx + cellOffset;
    const barCenter = i => barLeft(i) + barW / 2;

    for (let i = 0; i < count; i++) {
      const sl = slots[i];
      const bx = barLeft(i);
      const pH = Math.max(2, Math.round((sl.pax / yMax) * plotH));
      ctx.fillStyle = getLevel(sl.pax).color;
      ctx.beginPath();
      ctx.roundRect(bx, baseY - pH, barW, pH, [radius, radius, 0, 0]);
      ctx.fill();
      if (sl.base !== null && sl.base !== undefined) {
        const bH = Math.max(2, Math.round((sl.base / yMax) * plotH));
        ctx.fillStyle = 'rgba(0, 0, 0, 0.17)';
        ctx.beginPath();
        ctx.roundRect(bx, baseY - bH, barW, bH, [radius, radius, 0, 0]);
        ctx.fill();
      }
    }

    ctx.save();
    ctx.font = '700 11px Pretendard, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const hourMod = cfg.xLabelStepHours || 1;
    for (let i = 0; i < count; i++) {
      const sl = slots[i];
      if (sl.mins % 60 !== 0) continue;
      const h = Math.round(sl.mins / 60);
      if (hourMod > 1 && h !== 5 && h !== 24 && h % hourMod !== 0) continue;
      ctx.fillStyle = (i === cfg.pinIdx) ? '#0f172a' : '#64748b';
      ctx.fillText(cfg.showYAxis ? `${String(h).padStart(2, '0')}시` : `${String(h).padStart(2, '0')}`, barCenter(i), baseY + 8);
    }
    ctx.restore();

    if (cfg.pinIdx >= 0 && cfg.pinIdx < count) {
      const cx = barCenter(cfg.pinIdx);
      ctx.save();
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(cx - 1, 24, 2, baseY - 24);
      ctx.restore();
      drawPill(ctx, cx, 4, cfg.pinLabel, '#0f172a', W);
    }

    if (hoverIdx >= 0 && hoverIdx < count && hoverIdx !== cfg.pinIdx) {
      const sl = slots[hoverIdx];
      const cx = barCenter(hoverIdx);
      ctx.save();
      ctx.fillStyle = '#4f46e5';
      ctx.fillRect(cx - 1, 50, 2, baseY - 50);
      ctx.restore();
      drawPill(ctx, cx, 30, `${sl.label} · ${sl.pax.toLocaleString()}명`, '#4f46e5', W);
    }
  }

  // 이동 경로 상 혼잡도 추이 Canvas 차트 (경유 역 순서별 막대 + 추이선 + 평시 기준 + 양방향 선택)
  const _routeCanvasState = new WeakMap();
  function renderRouteProfileCanvas(container, cfg) {
    let st = _routeCanvasState.get(container);
    if (!st) {
      const canvas = document.createElement('canvas');
      canvas.className = 'chart-canvas';
      canvas.style.cursor = 'pointer';
      container.innerHTML = '';
      container.appendChild(canvas);
      st = { canvas, cfg, hoverIdx: -1 };
      _routeCanvasState.set(container, st);
      const hitIdx = e => {
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const { padL, stepPx, count } = st.geom || {};
        if (!count || mx < padL || mx >= padL + stepPx * count) return -1;
        return Math.max(0, Math.min(count - 1, Math.floor((mx - padL) / stepPx)));
      };
      canvas.addEventListener('pointermove', e => {
        if (e.pointerType !== 'mouse') return;
        const idx = hitIdx(e);
        if (idx !== st.hoverIdx) { st.hoverIdx = idx; drawRouteProfileCanvas(st); }
      });
      canvas.addEventListener('pointerdown', e => {
        const idx = hitIdx(e);
        if (idx >= 0) {
          st.hoverIdx = idx;
          if (st.cfg && typeof st.cfg.onSelect === 'function') st.cfg.onSelect(idx);
          else drawRouteProfileCanvas(st);
        }
      });
      canvas.addEventListener('pointerleave', e => {
        if (e.pointerType === 'mouse' && st.hoverIdx !== -1) {
          st.hoverIdx = -1;
          drawRouteProfileCanvas(st);
        }
      });
      new ResizeObserver(() => drawRouteProfileCanvas(st)).observe(container);
    }
    if (st.cfg && st.cfg.stops !== cfg.stops) st.hoverIdx = -1;
    st.cfg = cfg;
    drawRouteProfileCanvas(st);
  }

  function shortStationLabel(name) {
    return name.length > 5 ? `${name.slice(0, 5)}…` : name;
  }

  function drawRouteProfileCanvas(st) {
    const { canvas, cfg, hoverIdx } = st;
    if (!cfg || !cfg.stops || !cfg.stops.length) return;
    const W = canvas.parentElement.clientWidth;
    const H = canvas.parentElement.clientHeight;
    if (W < 40 || H < 40) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);

    const stops = cfg.stops;
    const count = stops.length;
    const padL = 50, padR = 18, padT = 58, padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const baseY = padT + plotH;

    const stepPx = plotW / count;
    let barW = Math.max(6, Math.min(34, Math.floor(stepPx * 0.56)));
    if (barW >= stepPx) barW = Math.max(2, Math.floor(stepPx - 1));
    const barCenter = i => padL + stepPx * (i + 0.5);
    const barLeft = i => barCenter(i) - barW / 2;
    st.geom = { padL, stepPx, count };

    const rawMax = Math.max(
      ...stops.map(s => Math.max(s.predicted_passengers, s.baseline_passengers ?? 0)),
      100,
    );
    const step = rawMax <= 1000 ? 250 : (rawMax <= 2500 ? 500 : (rawMax <= 5000 ? 1000 : 2000));
    const yMax = Math.ceil(rawMax / step) * step;

    // 수평 격자선 + Y축 눈금
    ctx.save();
    for (let k = 0; k <= 4; k++) {
      const frac = k / 4;
      const y = Math.round(padT + plotH * (1 - frac)) + 0.5;
      ctx.strokeStyle = k === 0 ? '#cbd5e1' : '#e2e8f0';
      ctx.lineWidth = 1;
      ctx.setLineDash(k === 0 ? [] : [4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = '#64748b';
      ctx.font = '700 11px Pretendard, sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(Math.round(yMax * frac).toLocaleString(), padL - 8, y);
    }
    ctx.restore();

    // 환승 구간 표시선
    ctx.save();
    for (let i = 0; i < count; i++) {
      if (!stops[i].is_transfer) continue;
      const tx = Math.round(barCenter(i)) + 0.5;
      ctx.strokeStyle = 'rgba(168, 85, 247, 0.55)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(tx, padT);
      ctx.lineTo(tx, baseY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#7e22ce';
      ctx.font = '800 9.5px Pretendard, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText('환승', tx, padT - 2);
    }
    ctx.restore();

    // 경유 역별 혼잡도 막대 + 평시 기준 오버레이
    const radius = barW >= 12 ? 5 : 2;
    const topYs = [];
    for (let i = 0; i < count; i++) {
      const s = stops[i];
      const bx = barLeft(i);
      const pH = Math.max(2, Math.round((s.predicted_passengers / yMax) * plotH));
      const topY = baseY - pH;
      topYs.push(topY);

      ctx.fillStyle = s.level.color;
      ctx.beginPath();
      ctx.roundRect(bx, topY, barW, pH, [radius, radius, 0, 0]);
      ctx.fill();

      if (s.baseline_passengers !== null && s.baseline_passengers !== undefined) {
        const bH = Math.max(2, Math.round((s.baseline_passengers / yMax) * plotH));
        ctx.fillStyle = 'rgba(0, 0, 0, 0.17)';
        ctx.beginPath();
        ctx.roundRect(bx, baseY - bH, barW, bH, [radius, radius, 0, 0]);
        ctx.fill();
      }

      if (i === cfg.selectedIdx || i === hoverIdx) {
        ctx.save();
        ctx.strokeStyle = i === cfg.selectedIdx ? '#0f172a' : '#4f46e5';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(bx + 1, topY + 1, Math.max(2, barW - 2), Math.max(2, pH - 1), [radius, radius, 0, 0]);
        ctx.stroke();
        ctx.restore();
      }
    }

    // 경로 이동 순서 추이선 + 정점 마커
    if (count > 1) {
      ctx.save();
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.42)';
      ctx.lineWidth = 1.5;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (let i = 0; i < count; i++) {
        const cx = barCenter(i);
        if (i === 0) ctx.moveTo(cx, topYs[i]);
        else ctx.lineTo(cx, topYs[i]);
      }
      ctx.stroke();
      ctx.restore();
    }
    for (let i = 0; i < count; i++) {
      const cx = barCenter(i);
      const r = (i === cfg.selectedIdx || i === hoverIdx) ? 4.2 : 2.8;
      ctx.save();
      ctx.fillStyle = stops[i].level.color;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(cx, topYs[i], r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // X축 라벨 (역명 + 도착 시각, 겹침 방지 간격 적용)
    const maxLabels = Math.max(2, Math.floor(plotW / 58));
    const labelStep = count <= maxLabels ? 1 : Math.ceil((count - 1) / (maxLabels - 1));
    ctx.save();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i < count; i++) {
      const isEdge = i === 0 || i === count - 1;
      const showByStep = i % labelStep === 0 && (count - 1 - i) >= Math.ceil(labelStep / 2);
      if (!isEdge && !showByStep) continue;
      const cx = barCenter(i);
      const s = stops[i];
      const highlight = isEdge || i === cfg.selectedIdx;
      ctx.font = highlight ? '800 10.5px Pretendard, sans-serif' : '700 10.5px Pretendard, sans-serif';
      ctx.fillStyle = highlight ? '#0f172a' : '#475569';
      ctx.fillText(shortStationLabel(s.station_name), cx, baseY + 8);
      ctx.font = '600 10px "JetBrains Mono", Consolas, monospace';
      ctx.fillStyle = '#64748b';
      ctx.fillText(s.arrival_time, cx, baseY + 23);
    }
    ctx.restore();

    // 선택된 경유 역 고정 핀
    if (cfg.selectedIdx >= 0 && cfg.selectedIdx < count) {
      const s = stops[cfg.selectedIdx];
      const cx = barCenter(cfg.selectedIdx);
      const prefix = cfg.selectedIdx === cfg.peakIdx ? '최혼잡 · ' : '';
      const pinLineH = Math.max(0, topYs[cfg.selectedIdx] - 24);
      if (pinLineH > 0) {
        ctx.save();
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(cx - 1, 24, 2, pinLineH);
        ctx.restore();
      }
      drawPill(
        ctx,
        cx,
        4,
        `${prefix}${s.station_name} ${s.arrival_time} · ${s.predicted_passengers.toLocaleString()}명`,
        '#0f172a',
        W,
      );
    }

    // 호버 경유 역 안내선(막대 상단까지만 연결) + 툴팁
    if (hoverIdx >= 0 && hoverIdx < count && hoverIdx !== cfg.selectedIdx) {
      const s = stops[hoverIdx];
      const cx = barCenter(hoverIdx);
      const hoverLineH = Math.max(0, topYs[hoverIdx] - 50);
      if (hoverLineH > 0) {
        ctx.save();
        ctx.fillStyle = '#4f46e5';
        ctx.fillRect(cx - 1, 50, 2, hoverLineH);
        ctx.restore();
      }
      drawPill(
        ctx,
        cx,
        30,
        `${s.station_name} (${s.arrival_time}) · ${s.predicted_passengers.toLocaleString()}명 · ${s.level.label}`,
        '#4f46e5',
        W,
      );
    }
  }

  function buildSlots(dateStr, stationId, stepMins) {
    const slots = [];
    if (stepMins === 60) {
      // 1시간 단위는 보간하지 않고 시간대 예측값을 그대로 쓴다 (막대 h시 = h시~h+1시)
      const pred = getStationSeries(dateStr, stationId);
      const base = getBaselineSeries(dateStr, stationId);
      for (let h = 5; h <= 24; h++) {
        slots.push({
          mins: h * 60,
          label: formatHourRange(h),
          pax: Math.max(0, Math.round(pred[h - 1])),
          base: base ? Math.max(0, Math.round(base[h - 1])) : null,
        });
      }
      return slots;
    }
    for (let m = 300; m <= 1440; m += stepMins) {
      slots.push({
        mins: m,
        label: m === 1440 ? '24:00' : fmtTime(m),
        pax: getSmoothPax(dateStr, stationId, m),
        base: getSmoothBaseline(dateStr, stationId, m),
      });
    }
    return slots;
  }

  function showDashboardError(err) {
    const box = document.getElementById('dashboard-error');
    document.getElementById('dashboard-error-text').textContent = `${err.message} (${err.code || 'ERROR'})`;
    box.classList.add('show');
  }
  function clearDashboardError() {
    document.getElementById('dashboard-error').classList.remove('show');
  }

  async function withNetwork(dateStr, wrapId, latencyEl, render) {
    const wrap = document.getElementById(wrapId);
    wrap.classList.add('loading-fade');
    latencyEl.textContent = '예측 데이터 조회 중...';
    try {
      const ms = await ensureNetwork(dateStr);
      clearDashboardError();
      render(ms);
    } catch (err) {
      showDashboardError(err);
    } finally {
      wrap.classList.remove('loading-fade');
    }
  }

  /* =========================================================
     TAB 2A: SIMPLE STATION LOOKUP
     ========================================================= */
  const sLine = document.getElementById('s-line');
  const sStation = document.getElementById('s-station');
  const sDate = document.getElementById('s-date');
  const simpleLatency = document.getElementById('simple-latency');
  let simpleResMins = 10;
  let sDatePicker = null;

  function populateSimpleStations(lineNum, preferredId) {
    sStation.innerHTML = '';
    const list = state.stations.filter(s => s.line === Number(lineNum));
    list.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s.id;
      opt.textContent = `${s.name} (${s.id})`;
      sStation.appendChild(opt);
    });
    if (preferredId && list.some(s => s.id === preferredId)) sStation.value = String(preferredId);
  }

  function renderSimpleLookup(fetchMs) {
    const sid = Number(sStation.value);
    const dateStr = sDate.value;
    const st = state.stationById.get(sid);
    if (!st) return;
    const dInfo = getDateInfo(dateStr);
    const pred = getStationSeries(dateStr, sid);
    const base = getBaselineSeries(dateStr, sid);

    document.getElementById('simple-title').innerHTML =
      `<span class="line-dot l${st.line}">${st.line}</span> ${escapeHtml(st.name)}역 시간대별 이용 예측` +
      `<span class="badge slate ${getDateColorClass(dInfo)}" style="margin-left:6px">${dInfo ? formatCalendarDate(dInfo) : dateStr}</span>` +
      farDateBadge(dateStr);

    const slots = buildSlots(dateStr, sid, simpleResMins);
    let peakSlotIdx = 0;
    for (let k = 1; k < slots.length; k++) if (slots[k].pax > slots[peakSlotIdx].pax) peakSlotIdx = k;
    const peakSlot = slots[peakSlotIdx];

    const top3 = pred.map((v, i) => ({ hour: i + 1, pax: v })).sort((a, b) => b.pax - a.pax).slice(0, 3);
    const totalPred = pred.reduce((a, b) => a + b, 0);
    const peakLvl = getLevel(peakSlot.pax);

    document.getElementById('sk-peak-hour').textContent =
      simpleResMins === 10 ? `${peakSlot.label} 전후` : formatHourRange(Math.floor(peakSlot.mins / 60));
    document.getElementById('sk-peak-pax').textContent = peakSlot.base !== null
      ? `예상 ${peakSlot.pax.toLocaleString()}명 · ${peakLvl.label} (평시 ${peakSlot.base.toLocaleString()}명)`
      : `예상 ${peakSlot.pax.toLocaleString()}명 · ${peakLvl.label}`;
    document.getElementById('sk-total-pax').textContent = `${totalPred.toLocaleString()}명`;
    if (base) {
      const totalBase = base.reduce((a, b) => a + b, 0);
      const diffPct = totalBase > 0 ? ((totalPred - totalBase) / totalBase * 100) : 0;
      document.getElementById('sk-base-total').textContent =
        `평시 기준 ${totalBase.toLocaleString()}명 (${diffPct >= 0 ? '+' : ''}${diffPct.toFixed(1)}%)`;
    } else {
      document.getElementById('sk-base-total').textContent = '평시 기준 프로파일 없음';
    }
    document.getElementById('sk-top3').innerHTML = top3.map((t, rank) => {
      const lv = getLevel(t.pax);
      return `<span class="lvl-pill ${lv.cls}">${rank + 1}위 ${t.hour}시 (${t.pax.toLocaleString()}명)</span>`;
    }).join('');
    document.getElementById('sk-top3-sub').textContent = '오전/오후 피크 집중 구간 · 전후 10~20분 분산 이동 권장';

    renderCrispBarCanvas(document.getElementById('combo-svg-wrap'), {
      slots,
      showYAxis: true,
      xLabelStepHours: 1,
      pinIdx: peakSlotIdx,
      pinLabel: `PEAK ${peakSlot.label} · ${peakSlot.pax.toLocaleString()}명`,
    });

    const resLabel = simpleResMins === 10
      ? '10분 단위 보간 · 시간당 환산 (05:00~24:00, 매시 30분 = 시간대 예측값)'
      : '1시간 단위 (05~24시)';
    simpleLatency.textContent = fetchMs !== undefined ? `API 응답 ${fetchMs}ms · ${resLabel}` : resLabel;
  }

  function refreshSimple() {
    withNetwork(sDate.value, 'subview-simple', simpleLatency, renderSimpleLookup);
  }

  function initSimpleView() {
    sDatePicker = initDatePicker('picker-s-date', sDate, refreshSimple);
    populateSimpleStations(1, 119);

    document.querySelectorAll('#res-toggle .res-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        simpleResMins = Number(btn.dataset.res);
        document.querySelectorAll('#res-toggle .res-btn').forEach(b => b.classList.toggle('active', b === btn));
        renderSimpleLookup();
      });
    });
    sLine.addEventListener('change', () => {
      document.querySelectorAll('#simple-presets .preset-chip').forEach(c => c.classList.remove('active'));
      populateSimpleStations(Number(sLine.value));
      renderSimpleLookup();
    });
    sStation.addEventListener('change', () => {
      document.querySelectorAll('#simple-presets .preset-chip').forEach(c => c.classList.remove('active'));
      renderSimpleLookup();
    });
    document.querySelectorAll('#simple-presets .preset-chip').forEach(chip => {
      chip.addEventListener('click', () => {
        document.querySelectorAll('#simple-presets .preset-chip').forEach(c => c.classList.remove('active'));
        chip.classList.add('active');
        sLine.value = chip.dataset.line;
        populateSimpleStations(Number(chip.dataset.line), Number(chip.dataset.sid));
        renderSimpleLookup();
      });
    });
  }

  /* =========================================================
     TAB 2B: ROUTE OFFSET CONGESTION
     ========================================================= */
  const selOrigin = document.getElementById('sel-origin');
  const selDest = document.getElementById('sel-dest');
  const selDate = document.getElementById('sel-date');
  const inpTime = document.getElementById('inp-time');
  const timeReadout = document.getElementById('time-readout');
  const routeLatency = document.getElementById('route-latency');
  let originPicker = null, destPicker = null, routeDatePicker = null;

  function timeStrToMins(str) {
    const [h, m] = str.split(':').map(Number);
    return h * 60 + m;
  }
  function setSliderTime(mins) {
    const clamped = Math.max(300, Math.min(1410, mins));
    inpTime.value = String(clamped);
    timeReadout.textContent = fmtTime(clamped);
  }
  function clearRoutePresets() {
    document.querySelectorAll('#route-presets .preset-chip').forEach(c => c.classList.remove('active'));
  }

  function renderRouteChart(res, selectedStopIdx, dateStr, onSelectStop) {
    const origin = res.stops[0];
    const dest = res.stops[res.stops.length - 1];
    const selectedStop = res.stops[selectedStopIdx] || res.peakStop;
    const peakIdx = res.stops.indexOf(res.peakStop);
    const dInfo = getDateInfo(dateStr);

    document.getElementById('detail-title').innerHTML =
      `<span class="line-dot l${origin.line_num}">${origin.line_num}</span> ${escapeHtml(origin.station_name)}` +
      ` → <span class="line-dot l${dest.line_num}">${dest.line_num}</span> ${escapeHtml(dest.station_name)} 이동 경로 혼잡도`;
    document.getElementById('detail-badge').textContent =
      `${selectedStop.station_name} (${selectedStop.arrival_time}) · ${selectedStop.predicted_passengers.toLocaleString()}명 (${selectedStop.level.label})`;
    const dateBadge = document.getElementById('detail-date-badge');
    dateBadge.textContent = dInfo ? formatCalendarDate(dInfo) : dateStr;
    dateBadge.className = `badge slate ${getDateColorClass(dInfo)}`;

    document.getElementById('detail-sub').innerHTML =
      `경유 <b>${res.stops.length}개 역</b> 도착 시각 기준 추이 · ` +
      `최혼잡 <b>${escapeHtml(res.peakStop.station_name)} (${res.peakStop.arrival_time}, ${res.peakStop.predicted_passengers.toLocaleString()}명)</b> · ` +
      `경로 평균 <b>${res.avgPax.toLocaleString()}명</b>`;

    renderRouteProfileCanvas(document.getElementById('station-chart'), {
      stops: res.stops,
      selectedIdx: selectedStopIdx,
      peakIdx,
      onSelect: onSelectStop,
    });
  }

  function renderRouteDashboard(fetchMs) {
    const oId = Number(selOrigin.value);
    const dId = Number(selDest.value);
    const dateStr = selDate.value;
    if (!state.stationById.has(oId) || !state.stationById.has(dId)) return;
    const departStr = fmtTime(Number(inpTime.value || 430));
    timeReadout.textContent = departStr;

    const res = evaluateRouteWithOffsets(oId, dId, dateStr, departStr);
    const earlyMins = Math.max(300, res.startMins - 10);
    const earlyRes = evaluateRouteWithOffsets(oId, dId, dateStr, fmtTime(earlyMins));
    const diffPct = res.avgPax > 0 ? Math.round(((earlyRes.avgPax - res.avgPax) / res.avgPax) * 100) : 0;

    document.getElementById('rs-duration').textContent =
      `${res.totalMins}분 / ${res.stops.length}개 역` + (res.transfers.length ? ` (환승 ${res.transfers.length})` : '');
    document.getElementById('rs-times').textContent = `${departStr} -> ${res.stops[res.stops.length - 1].arrival_time}`;
    document.getElementById('rs-peak').textContent = `${res.peakStop.station_name} (${res.peakStop.arrival_time} · ${res.peakStop.predicted_passengers.toLocaleString()}명)`;
    document.getElementById('rs-alt').textContent = `${fmtTime(earlyMins)} 출발 시 ${diffPct >= 0 ? '+' : ''}${diffPct}%`;
    document.getElementById('offset-banner').querySelector('span').innerHTML =
      `출발 시각(<b>${departStr}</b>) 기준 경유 <b>${res.stops.length}개 역</b>의 도착 시각별 예측 혼잡도입니다.` +
      farDateBadge(dateStr);

    const listEl = document.getElementById('route-list');
    listEl.innerHTML = '';
    const maxRoutePax = Math.max(...res.stops.map(s => s.predicted_passengers), 500);
    const scaleMax = Math.max((state.thresholds ? state.thresholds.crowded : 0) * 1.8, maxRoutePax);
    let selectedStopIdx = res.stops.indexOf(res.peakStop);

    const selectStop = (idx, scrollRow) => {
      selectedStopIdx = idx;
      [...listEl.children].forEach((c, i) => c.classList.toggle('selected', i === idx));
      if (scrollRow && listEl.children[idx]) {
        listEl.children[idx].scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
      renderRouteChart(res, selectedStopIdx, dateStr, i => selectStop(i, true));
    };

    res.stops.forEach((s, idx) => {
      const row = document.createElement('div');
      row.className = 'route-stop' + (idx === selectedStopIdx ? ' selected' : '') + (s.is_transfer ? ' is-transfer' : '');
      const barPct = Math.max(4, Math.min(100, Math.round((s.predicted_passengers / scaleMax) * 100)));
      const roleTag = idx === 0
        ? '<span class="badge green" style="padding:1px 6px;font-size:10px">출발</span>'
        : (idx === res.stops.length - 1
          ? '<span class="badge navy" style="padding:1px 6px;font-size:10px">도착</span>'
          : (s.is_transfer ? '<span class="badge purple" style="padding:1px 6px;font-size:10px">환승 +4분</span>' : ''));
      row.innerHTML = `
        <div class="stop-time"><b>${s.arrival_time}</b></div>
        <span class="line-dot l${s.line_num}">${s.line_num}</span>
        <div>
          <div class="stop-name">${escapeHtml(s.station_name)} ${roleTag}</div>
          <div class="stop-sub">${s.line_num}호선 · ${s.slot_time} 구간 기준</div>
        </div>
        <div class="mini-bar-wrap"><div class="mini-bar-fill" style="width:${barPct}%;background:${s.level.color}"></div></div>
        <div class="stop-pax">${s.predicted_passengers.toLocaleString()}명</div>
        <span class="lvl-pill ${s.level.cls}">${s.level.label}</span>
      `;
      row.addEventListener('click', () => selectStop(idx, false));
      listEl.appendChild(row);
    });

    renderRouteChart(res, selectedStopIdx, dateStr, i => selectStop(i, true));
    routeLatency.textContent = fetchMs !== undefined
      ? `API 응답 ${fetchMs}ms · 경유 ${res.stops.length}개 역`
      : `경유 ${res.stops.length}개 역 · 도착 시각 기준 예측`;
  }

  function refreshRoute() {
    withNetwork(selDate.value, 'subview-route', routeLatency, renderRouteDashboard);
  }

  function presetDate(kind) {
    const tomorrow = addDays(todayKst(), 1);
    const pool = state.dates.filter(d => d.date >= tomorrow);
    const match = kind === 'saturday'
      ? pool.find(d => d.weekday === '토')
      : pool.find(d => d.type === '평일');
    return (match || pool[0] || state.dates[0]).date;
  }

  function initRouteView() {
    originPicker = initStationPicker('picker-origin', selOrigin, () => { clearRoutePresets(); renderRouteDashboard(); });
    destPicker = initStationPicker('picker-dest', selDest, () => { clearRoutePresets(); renderRouteDashboard(); });
    routeDatePicker = initDatePicker('picker-route-date', selDate, () => { clearRoutePresets(); refreshRoute(); });

    inpTime.addEventListener('input', () => { clearRoutePresets(); renderRouteDashboard(); });
    document.querySelectorAll('#route-presets .preset-chip').forEach(chip => {
      chip.addEventListener('click', () => {
        clearRoutePresets();
        chip.classList.add('active');
        selOrigin.value = chip.dataset.o;
        selDest.value = chip.dataset.d;
        originPicker.sync();
        destPicker.sync();
        selDate.value = presetDate(chip.dataset.day);
        routeDatePicker.sync();
        setSliderTime(timeStrToMins(chip.dataset.time));
        refreshRoute();
      });
    });
    document.getElementById('btn-shift-early').addEventListener('click', () => {
      setSliderTime(Number(inpTime.value || 430) - 10);
      renderRouteDashboard();
    });
    document.getElementById('btn-shift-late').addEventListener('click', () => {
      setSliderTime(Number(inpTime.value || 430) + 10);
      renderRouteDashboard();
    });

    const firstPreset = document.querySelector('#route-presets .preset-chip.active');
    selOrigin.value = firstPreset.dataset.o;
    selDest.value = firstPreset.dataset.d;
    selDate.value = presetDate(firstPreset.dataset.day);
    originPicker.sync();
    destPicker.sync();
    routeDatePicker.sync();
    setSliderTime(timeStrToMins(firstPreset.dataset.time));
  }

  /* =========================================================
     TAB 3: NATURAL LANGUAGE AUI (POST /api/v1/chat · Ollama Gemma / Gemini + SKILL.md)
     ========================================================= */
  const chatMessages = document.getElementById('chat-messages');
  const chatInput = document.getElementById('chat-input');
  const chatSubmit = document.getElementById('chat-submit');
  let chatSessionId = null;
  let auiBusy = false;
  let llmModelName = '';
  const backendSelect = document.getElementById('chat-backend');
  const externalNote = document.getElementById('chat-external-note');
  const chatBackends = new Map();

  function currentBackend() {
    return chatBackends.get(backendSelect.value) || null;
  }
  function onBackendChange() {
    const b = currentBackend();
    externalNote.hidden = !(b && b.sends_to_external);
    if (b) {
      llmModelName = b.model;
      document.getElementById('chat-model-name').textContent = `${b.model} · ${b.label}`;
      document.getElementById('llm-card-title').textContent = b.uses_local_gpu ? '로컬 LLM (Ollama)' : `외부 LLM (${b.label})`;
      document.getElementById('llm-card-model').textContent = b.model;
    }
  }
  async function loadChatBackends() {
    try {
      const res = await apiFetch('/chat/backends');
      chatBackends.clear();
      res.backends.forEach(b => chatBackends.set(b.id, b));
      backendSelect.innerHTML = res.backends.map(b =>
        `<option value="${escapeHtml(b.id)}"${b.available ? '' : ' disabled'}>${escapeHtml(b.label)}${b.available ? '' : ' (설정 안 됨)'}</option>`
      ).join('');
      backendSelect.value = res.default;
      onBackendChange();
    } catch (err) {
      /* 백엔드 목록을 못 받으면 서버 기본값으로 질문한다 */
    }
  }
  backendSelect.addEventListener('change', onBackendChange);

  function chatTs() {
    const t = fmtKstDateTime(new Date(), true).slice(11);
    const h24 = Number(t.slice(0, 2));
    const h12 = h24 > 12 ? h24 - 12 : (h24 === 0 ? 12 : h24);
    return `${h24 >= 12 ? '오후' : '오전'} ${h12}:${t.slice(3)}`;
  }

  function addChatMessage(role, htmlContent, metaText = '') {
    const wrap = document.createElement('div');
    wrap.className = `msg ${role}`;
    wrap.innerHTML = `<div class="msg-bubble">${htmlContent}</div>${metaText ? `<div class="msg-meta">${escapeHtml(metaText)}</div>` : ''}`;
    chatMessages.appendChild(wrap);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return wrap;
  }

  // LLM 답변(Markdown) → 안전한 HTML. 원문은 먼저 이스케이프한 뒤 제한된 문법만 태그로 바꾼다.
  function renderInline(text) {
    return escapeHtml(text)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
      .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<i>$2</i>');
  }
  function renderMarkdown(md) {
    const lines = String(md).replace(/\r\n/g, '\n').split('\n');
    const out = [];
    let i = 0;
    const isTableSep = l => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
    const splitRow = l => l.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (line.trim().startsWith('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const head = splitRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().startsWith('|')) { rows.push(splitRow(lines[i])); i++; }
        out.push(`<div class="bot-data-box"><table class="md-table"><thead><tr>${head.map(c => `<th>${renderInline(c)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${renderInline(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`);
        continue;
      }
      const heading = line.match(/^\s*(#{1,6})\s+(.*)$/);
      if (heading) { out.push(`<h4>${renderInline(heading[2])}</h4>`); i++; continue; }
      if (/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(line)) { out.push('<hr>'); i++; continue; }
      if (/^\s*[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) { items.push(lines[i].replace(/^\s*[-*]\s+/, '')); i++; }
        out.push(`<ul>${items.map(t => `<li>${renderInline(t)}</li>`).join('')}</ul>`);
        continue;
      }
      if (/^\s*\d+[.)]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) { items.push(lines[i].replace(/^\s*\d+[.)]\s+/, '')); i++; }
        out.push(`<ol>${items.map(t => `<li>${renderInline(t)}</li>`).join('')}</ol>`);
        continue;
      }
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^\s*(#{1,6}\s|[-*]\s|\d+[.)]\s|\|)/.test(lines[i])) { para.push(renderInline(lines[i])); i++; }
      if (para.length) out.push(`<p>${para.join('<br>')}</p>`);
      else { out.push(`<p>${renderInline(line)}</p>`); i++; }
    }
    return out.join('');
  }

  // 실제 응답을 문자 단위로 순차 표시 (표는 블록 단위 페이드인). 전체 연출 시간은 약 2.5초 이내.
  async function streamHtmlIntoBubble(bubble, fullHtml) {
    const tmp = document.createElement('div');
    tmp.innerHTML = fullHtml;
    const totalChars = tmp.textContent.length || 1;
    const charsPerTick = Math.max(1, Math.ceil(totalChars / 220));
    bubble.innerHTML = '';
    const caret = document.createElement('span');
    caret.className = 'stream-caret';
    bubble.appendChild(caret);

    async function walk(srcParent, dstParent) {
      for (const node of [...srcParent.childNodes]) {
        if (node.nodeType === Node.TEXT_NODE) {
          const text = node.textContent;
          const tNode = document.createTextNode('');
          dstParent.appendChild(tNode);
          tNode.after(caret);
          const chars = [...text];
          for (let k = 0; k < chars.length; k += charsPerTick) {
            tNode.textContent += chars.slice(k, k + charsPerTick).join('');
            chatMessages.scrollTop = chatMessages.scrollHeight;
            await sleep(11);
          }
        } else if (node.nodeType === Node.ELEMENT_NODE) {
          if (node.classList.contains('bot-data-box')) {
            const box = node.cloneNode(true);
            box.style.opacity = '0';
            box.style.transition = 'opacity .3s ease';
            dstParent.appendChild(box);
            box.after(caret);
            await sleep(60);
            box.style.opacity = '1';
            chatMessages.scrollTop = chatMessages.scrollHeight;
            await sleep(280);
          } else {
            const el = document.createElement(node.tagName);
            for (const attr of node.attributes) el.setAttribute(attr.name, attr.value);
            dstParent.appendChild(el);
            await walk(node, el);
            el.after(caret);
          }
        }
      }
    }
    await walk(tmp, bubble);
    caret.remove();
  }

  function setTraceStep(n, st, badgeText, codeText) {
    const el = document.getElementById(`tr-${n}`);
    const badge = document.getElementById(`tr${n}-st`);
    el.classList.toggle('active', st === 'active' || st === 'done');
    badge.className = st === 'done' ? 'badge green' : (st === 'active' ? 'badge amber' : (st === 'error' ? 'badge red' : 'badge slate'));
    badge.textContent = badgeText;
    if (codeText !== undefined) document.getElementById(`tr${n}-code`).textContent = codeText;
  }

  function describeToolCall(tc) {
    const args = tc.arguments || {};
    if (tc.tool === 'get_predictions') {
      const qs = new URLSearchParams();
      if (args.station_id !== undefined) qs.append('station_id', args.station_id);
      if (args.date !== undefined) qs.append('date', args.date);
      const hours = Array.isArray(args.hour) ? args.hour : (args.hour !== undefined ? [args.hour] : []);
      hours.forEach(h => qs.append('hour', h));
      return `GET /api/v1/predictions?${qs.toString()} → ${tc.status_code}`;
    }
    if (tc.tool === 'get_predictions_by_minute') {
      const qs = new URLSearchParams();
      if (args.station_id !== undefined) qs.append('station_id', args.station_id);
      if (args.date !== undefined) qs.append('date', args.date);
      const times = Array.isArray(args.times) ? args.times : (args.times !== undefined ? [args.times] : []);
      times.forEach(t => qs.append('time', t));
      if (args.step_minutes !== undefined) qs.append('step_minutes', args.step_minutes);
      return `GET /api/v1/predictions/minutely?${qs.toString()} → ${tc.status_code}`;
    }
    if (tc.tool === 'get_calendar') {
      const qs = new URLSearchParams();
      if (args.date_from !== undefined) qs.append('date_from', args.date_from);
      qs.append('date_to', args.date_to !== undefined ? args.date_to : (args.date_from !== undefined ? args.date_from : ''));
      return `GET /api/v1/calendar?${qs.toString()} → ${tc.status_code}`;
    }
    if (tc.tool === 'get_model_info') return `GET /api/v1/model-info → ${tc.status_code}`;
    if (tc.tool === 'list_stations') {
      return `GET /api/v1/stations${args.line_num !== undefined ? `?line_num=${args.line_num}` : ''} → ${tc.status_code}`;
    }
    return `${tc.tool}(${JSON.stringify(args)}) → ${tc.status_code}`;
  }

  function setModelName(name) {
    if (!name) return;
    llmModelName = name;
    const b = currentBackend();
    document.getElementById('chat-model-name').textContent = `${name} · ${b ? b.label : 'LLM'}`;
    document.getElementById('llm-card-model').textContent = name;
  }

  function resetTrace() {
    setTraceStep(1, 'idle', '대기', 'SKILL.md 규칙에 따라 역 이름·별칭을 search_stations 도구로 해석합니다.');
    setTraceStep(2, 'idle', '대기', 'GET /api/v1/predictions');
    setTraceStep(3, 'idle', '대기', '조회된 예측 인원을 자연어 안내문으로 변환합니다.');
    document.getElementById('trace-elapsed').textContent = '-';
  }

  const CHAT_ERROR_HINTS = {
    MODEL_UPDATING: '정기 모델 학습 중에는 GPU를 학습에 우선 배정합니다. 학습이 끝난 뒤 다시 질문해 주세요.',
    LLM_UNAVAILABLE: '응답 모델 서버에 연결하지 못했습니다. 다른 모델을 고르거나 잠시 후 다시 시도해 주세요.',
    BACKEND_UNAVAILABLE: '서버에 설정되지 않은 모델입니다. 다른 모델을 골라 주세요.',
    NETWORK_ERROR: 'API 서버(uvicorn)가 실행 중인지 확인해 주세요.',
    RATE_LIMITED: '시연 서버의 GPU와 외부 API 사용량을 여러 사용자가 나눠 쓰고 있어 질문 횟수를 제한합니다.',
  };

  async function handleUserQuery(query) {
    query = query.trim();
    if (!query || auiBusy) return;
    auiBusy = true;
    chatSubmit.disabled = true;
    addChatMessage('user', escapeHtml(query), `사용자 질의 · ${chatTs()}`);

    const wrap = addChatMessage('bot', '', '');
    const bubble = wrap.querySelector('.msg-bubble');
    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    wrap.appendChild(meta);

    resetTrace();
    const t0 = performance.now();
    const waitLabel = () => `${((performance.now() - t0) / 1000).toFixed(1)}초`;
    const thinking = () => {
      bubble.innerHTML = `<span class="typing-dots"><i></i><i></i><i></i><span style="margin-left:4px">Skill 규칙 적용 · 예측 도구 호출 중... ${waitLabel()}</span></span>`;
      document.getElementById('trace-elapsed').textContent = waitLabel();
    };
    thinking();
    const timer = setInterval(thinking, 200);
    setTraceStep(1, 'active', '추론 중', `[${llmModelName || 'LLM'}] SKILL.md + 현재 KST 달력 + model-info 주입\n질의: ${query}`);

    try {
      const backend = currentBackend();
      const res = await apiFetch('/chat', { method: 'POST', body: { message: query, session_id: chatSessionId, backend: backend ? backend.id : undefined } });
      clearInterval(timer);
      chatSessionId = res.session_id;
      setModelName(res.model);

      const calls = res.tool_calls || [];
      const lookups = calls.filter(tc => tc.tool === 'search_stations');
      const queries = calls.filter(tc => tc.tool !== 'search_stations');
      setTraceStep(1, 'done', `완료 · ${lookups.length}회`,
        lookups.length
          ? lookups.map(tc => `search_stations(${JSON.stringify(tc.arguments)}) → ${tc.status_code}`).join('\n')
          : '역 검색 도구 호출 없음');
      setTraceStep(2, queries.length ? 'done' : 'idle', queries.length ? `완료 · ${queries.length}회` : '호출 없음',
        queries.length ? queries.map(describeToolCall).join('\n') : '예측 API 호출 없음 (Skill 규칙상 되묻기·범위 밖 안내)');
      setTraceStep(3, 'active', '생성 중', `[${res.model}] 응답 ${(res.elapsed_ms / 1000).toFixed(1)}초 · 도구 호출 ${calls.length}회`);
      document.getElementById('trace-elapsed').textContent = `${(res.elapsed_ms / 1000).toFixed(1)}초`;

      await streamHtmlIntoBubble(bubble, renderMarkdown(res.answer));
      setTraceStep(3, 'done', '완료');
      meta.textContent = `${res.model} · ${(res.elapsed_ms / 1000).toFixed(1)}초 · 도구 ${calls.length}회 · ${chatTs()}`;
    } catch (err) {
      clearInterval(timer);
      bubble.classList.add('error');
      const hint = CHAT_ERROR_HINTS[err.code] || '';
      bubble.innerHTML = `<b>${escapeHtml(err.message)}</b>${hint ? `<br><span style="font-size:12px">${escapeHtml(hint)}</span>` : ''}`;
      meta.textContent = `${err.code || 'ERROR'} · ${chatTs()}`;
      setTraceStep(1, 'error', '실패', `${err.code}: ${err.message}`);
    } finally {
      chatMessages.scrollTop = chatMessages.scrollHeight;
      auiBusy = false;
      chatSubmit.disabled = false;
    }
  }

  function showChatWelcome() {
    addChatMessage(
      'bot',
      `안녕하세요. <b>Busan-MetroFlow 자연어 AUI</b>입니다.<br>
       원하는 <b>역사·날짜·시간대</b>를 자연어로 입력하시면, 선택한 LLM이 Skill 규칙에 따라 사전 예측 API를 조회해 이용객 수와 한산한 시간을 안내해 드립니다.`,
      'skills/busan-metro/SKILL.md'
    );
  }

  document.querySelectorAll('.q-chip').forEach(chip => chip.addEventListener('click', () => handleUserQuery(chip.dataset.q)));
  document.getElementById('chat-form').addEventListener('submit', e => {
    e.preventDefault();
    const q = chatInput.value.trim();
    if (!q || auiBusy) return;
    chatInput.value = '';
    handleUserQuery(q);
  });
  document.getElementById('btn-new-chat').addEventListener('click', async () => {
    if (auiBusy) return;
    const sid = chatSessionId;
    chatSessionId = null;
    chatMessages.innerHTML = '';
    resetTrace();
    showChatWelcome();
    if (sid) {
      try { await apiFetch(`/chat/${encodeURIComponent(sid)}`, { method: 'DELETE' }); } catch (err) { /* 세션은 TTL로 만료됨 */ }
    }
  });
  showChatWelcome();

  /* =========================================================
     BOOTSTRAP
     ========================================================= */
  const CALENDAR_CHUNK_DAYS = 92;  // GET /calendar 최대 기간 (api/calendar.py MAX_CALENDAR_SPAN_DAYS)

  async function loadCalendarRange(from, to) {
    const chunks = [];
    for (let start = from; start <= to; start = addDays(start, CALENDAR_CHUNK_DAYS)) {
      const end = addDays(start, CALENDAR_CHUNK_DAYS - 1) < to ? addDays(start, CALENDAR_CHUNK_DAYS - 1) : to;
      chunks.push(apiFetch('/calendar', { params: { date_from: start, date_to: end } }));
    }
    return (await Promise.all(chunks)).flat();
  }

  function buildDateList(calendarDays, info) {
    const today = todayKst();
    const usable = calendarDays.filter(d => d.date >= info.available_from && d.date <= info.available_to && d.date >= today);
    return usable.map(d => ({
      date: d.date,
      weekday: WEEKDAY_KO[d.weekday],
      is_holiday: !!d.is_holiday,
      is_weekend: d.is_weekend,
      type: d.is_holiday ? '공휴일' : (d.is_weekend ? '주말' : '평일'),
    }));
  }

  async function bootstrap() {
    loadChatBackends();
    apiFetch('/ops/status').then(renderOpsStatus).catch(err => {
      appendLog('[SYSTEM]', `운영 상태 조회 실패: ${err.message}`, 'log-warn');
      agentThought.innerHTML = '<b>AI Agent 상태:</b> 운영 상태를 불러오지 못했습니다.';
    });

    let stations;
    try {
      stations = await apiFetch('/stations');
    } catch (err) {
      setServicePill('err', 'API 연결 실패');
      showDashboardError(err);
      return;
    }
    state.stations = stations.map(s => ({ id: s.station_id, name: s.station_name, line: s.line_num, lat: s.lat, lng: s.lng }));
    state.stationById = new Map(state.stations.map(s => [s.id, s]));
    buildRouteGraph(state.stations);

    try {
      state.modelInfo = await apiFetch('/model-info');
    } catch (err) {
      setServicePill(err.status === 503 ? 'warn' : 'err', err.status === 503 ? '예측 저장소 미준비' : 'API 연결 실패');
      showDashboardError(err);
      return;
    }
    const info = state.modelInfo;
    setServicePill('ok', `예측 서비스 정상 · ${info.available_from} ~ ${info.available_to}`);

    const today = todayKst();
    const from = info.available_from > today ? info.available_from : today;
    try {
      state.dates = buildDateList(await loadCalendarRange(from, info.available_to), info);
      state.dateByStr = new Map(state.dates.map(d => [d.date, d]));
    } catch (err) {
      showDashboardError(err);
      return;
    }
    if (!state.dates.length) {
      showDashboardError({ message: '오늘 이후 조회 가능한 예측 날짜가 없습니다.', code: 'DATE_OUT_OF_RANGE' });
      return;
    }

    sDate.value = presetDate('weekday');
    initSimpleView();
    initRouteView();
    sDatePicker.sync();
    refreshRoute();
    refreshSimple();
  }

  bootstrap();
})();
