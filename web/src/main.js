// Browser entry. Fetches only the api/ JSON contract; no SQLite access here.
import { createComponents } from './charts.js';
import {
  filterRuns,
  recoveryIndex,
  scopeCharts,
  sortRuns,
} from './data.js';

const API = window.CRUCIBLE_API || 'http://localhost:8000';
const h = window.React.createElement;
const { ParetoChart, BitwidthChart, LayerSensitivityChart, LineagePanel } =
  createComponents({ React: window.React, echarts: window.echarts });
const root = window.ReactDOM.createRoot(document.getElementById('app'));

const THEME_KEY = 'crucible-theme';
const DEFAULT_DB = 'runs/m2-methods/crucible.db';
const initialDb = new URLSearchParams(window.location.search).get('db') || '';

const state = {
  db: initialDb,
  dbInput: initialDb,
  stage: '',
  status: '',
  limit: '',
  query: '',
  sortKey: 'created_at',
  sortDir: 'desc',
  selectedId: null,
  runs: [],
  charts: null,
  loading: true,
  error: null,
  theme:
    window.localStorage.getItem(THEME_KEY) ||
    (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
      ? 'dark'
      : 'light'),
};
document.documentElement.dataset.theme = state.theme;

let loadToken = 0;

function queryString() {
  const params = new URLSearchParams();
  if (state.db) params.set('db', state.db);
  if (state.stage) params.set('stage', state.stage);
  if (state.status) params.set('status', state.status);
  if (state.limit) params.set('limit', state.limit);
  return params.toString();
}

async function getJSON(path) {
  const query = queryString();
  const response = await fetch(`${API}${path}${query ? `?${query}` : ''}`);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function load() {
  const token = ++loadToken;
  state.loading = true;
  state.error = null;
  render();
  Promise.all([getJSON('/runs'), getJSON('/charts')])
    .then(([runsPayload, charts]) => {
      if (token !== loadToken) return;
      state.runs = runsPayload.runs || [];
      state.charts = charts;
      state.loading = false;
      const ids = new Set(state.runs.map((record) => record.run_id));
      if (state.selectedId && !ids.has(state.selectedId)) state.selectedId = null;
      render();
    })
    .catch((error) => {
      if (token !== loadToken) return;
      state.loading = false;
      state.error = error.message;
      render();
    });
}

function visibleView() {
  const recovery = recoveryIndex(state.charts && state.charts.pareto && state.charts.pareto.points);
  const matched = filterRuns(state.runs, state.query);
  const sorted = sortRuns(matched, state.sortKey, state.sortDir, recovery);
  const ids = new Set(sorted.map((record) => record.run_id));
  return { sorted, ids, charts: scopeCharts(state.charts, ids) };
}

function applyDb(nextDb) {
  state.db = nextDb;
  state.selectedId = null;
  const url = new URL(window.location.href);
  if (nextDb) url.searchParams.set('db', nextDb);
  else url.searchParams.delete('db');
  window.history.replaceState(null, '', url);
  load();
}

function exportView(sorted, charts) {
  const payload = {
    exported_at: new Date().toISOString(),
    filters: {
      db: state.db || DEFAULT_DB,
      stage: state.stage || null,
      status: state.status || null,
      limit: state.limit || null,
      query: state.query || null,
      sort: { key: state.sortKey, dir: state.sortDir },
    },
    runs: sorted,
    charts,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const anchor = document.createElement('a');
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  anchor.href = URL.createObjectURL(blob);
  anchor.download = `crucible-view-${stamp}.json`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(anchor.href);
}

function Field({ label, className, children }) {
  return h('label', { className: `field ${className || ''}` }, [
    h('span', { key: 'label' }, label),
    children,
  ]);
}

function Select({ value, onChange, options }) {
  return h(
    'select',
    { value, onChange: (event) => onChange(event.target.value) },
    options.map(([optionValue, label]) =>
      h('option', { key: optionValue, value: optionValue }, label)
    )
  );
}

function App({ view, selected, onSelect }) {
  const { sorted, charts } = view;
  const total = state.runs.length;

  const main = state.error
    ? h('section', { className: 'panel error' }, [
        h('strong', { key: 'title' }, '加载失败'),
        h('p', { key: 'message' }, state.error),
        h(
          'button',
          { key: 'retry', type: 'button', className: 'primary', onClick: () => load() },
          '重试'
        ),
      ])
    : !state.charts && state.loading
      ? h('section', { className: 'panel loading' }, '加载中…')
      : h('div', { className: 'layout' }, [
          h(
            'aside',
            { key: 'side', className: 'sidebar' },
            h(LineagePanel, {
              data: charts && charts.lineage,
              selectedId: selected,
              runIds: sorted.map((record) => record.run_id),
              onSelect,
            })
          ),
          h('div', { key: 'charts', className: 'charts' }, [
            h(ParetoChart, {
              key: 'pareto',
              data: charts && charts.pareto,
              onDrill: onSelect,
              theme: state.theme,
            }),
            h(BitwidthChart, {
              key: 'bitwidth',
              data: charts && charts.bitwidth,
              onDrill: onSelect,
              theme: state.theme,
            }),
            h(LayerSensitivityChart, {
              key: 'layer',
              data: charts && charts.layer_sensitivity,
              onDrill: onSelect,
              theme: state.theme,
            }),
          ]),
        ]);

  return h('div', { className: 'app' }, [
    h('header', { key: 'header', className: 'topbar' }, [
      h('div', { key: 'brand', className: 'brand' }, [
        h('h1', { key: 'title' }, 'Crucible · 量化对比面板'),
        h(
          'p',
          { key: 'sub', className: 'note' },
          '只读 Run Record JSON；点图或列表下钻到完整血缘。'
        ),
      ]),
      h('div', { key: 'actions', className: 'actions' }, [
        h(
          'button',
          {
            key: 'theme',
            type: 'button',
            onClick: () => {
              state.theme = state.theme === 'dark' ? 'light' : 'dark';
              document.documentElement.dataset.theme = state.theme;
              window.localStorage.setItem(THEME_KEY, state.theme);
              render();
            },
          },
          state.theme === 'dark' ? '浅色' : '深色'
        ),
        h(
          'button',
          {
            key: 'export',
            type: 'button',
            disabled: !charts,
            onClick: () => exportView(sorted, charts),
          },
          '导出当前视图 JSON'
        ),
      ]),
    ]),
    h('section', { key: 'filters', className: 'filters' }, [
      h(Field, { key: 'db', label: '数据库（?db=）', className: 'search' }, [
        h('div', { key: 'row', className: 'inline' }, [
          h('input', {
            key: 'input',
            type: 'text',
            value: state.dbInput,
            title: state.dbInput || DEFAULT_DB,
            placeholder: `默认 ${DEFAULT_DB}`,
            onChange: (event) => {
              state.dbInput = event.target.value;
              render();
            },
            onKeyDown: (event) => {
              if (event.key === 'Enter') applyDb(state.dbInput.trim());
            },
          }),
          h(
            'button',
            {
              key: 'apply',
              type: 'button',
              onClick: () => applyDb(state.dbInput.trim()),
            },
            '应用'
          ),
        ]),
      ]),
      h(Field, { key: 'stage', label: '阶段' }, [
        h(Select, {
          key: 'select',
          value: state.stage,
          options: [
            ['', '全部阶段'],
            ['quantize', 'quantize'],
            ['validate', 'validate'],
            ['evaluate', 'evaluate'],
            ['compare', 'compare'],
          ],
          onChange: (value) => {
            state.stage = value;
            state.selectedId = null;
            load();
          },
        }),
      ]),
      h(Field, { key: 'status', label: '状态' }, [
        h(Select, {
          key: 'select',
          value: state.status,
          options: [
            ['', '全部状态'],
            ['succeeded', 'succeeded'],
            ['failed', 'failed'],
            ['interrupted', 'interrupted'],
          ],
          onChange: (value) => {
            state.status = value;
            state.selectedId = null;
            load();
          },
        }),
      ]),
      h(Field, { key: 'limit', label: '条数上限' }, [
        h(Select, {
          key: 'select',
          value: state.limit,
          options: [
            ['', '全部'],
            ['50', '50'],
            ['100', '100'],
            ['200', '200'],
          ],
          onChange: (value) => {
            state.limit = value;
            state.selectedId = null;
            load();
          },
        }),
      ]),
      h(Field, { key: 'query', label: '搜索 run / 模型 / adapter', className: 'search' }, [
        h('input', {
          key: 'input',
          type: 'search',
          value: state.query,
          placeholder: '子串匹配',
          onChange: (event) => {
            state.query = event.target.value;
            render();
          },
        }),
      ]),
      h(Field, { key: 'sort', label: '排序' }, [
        h('div', { key: 'row', className: 'inline' }, [
          h(Select, {
            key: 'key',
            value: state.sortKey,
            options: [
              ['created_at', '创建时间'],
              ['recovery', '恢复率'],
            ],
            onChange: (value) => {
              state.sortKey = value;
              render();
            },
          }),
          h(
            'button',
            {
              key: 'dir',
              type: 'button',
              title: '切换升降序',
              onClick: () => {
                state.sortDir = state.sortDir === 'desc' ? 'asc' : 'desc';
                render();
              },
            },
            state.sortDir === 'desc' ? '降序 ↓' : '升序 ↑'
          ),
        ]),
      ]),
    ]),
    h('div', { key: 'summary', className: 'summary' }, [
      h('span', { key: 'count' }, `${sorted.length} / ${total} 条 Run`),
      h('span', { key: 'db' }, `库：${state.db || DEFAULT_DB}`),
      state.loading ? h('span', { key: 'loading', className: 'note' }, '刷新中…') : null,
    ]),
    main,
  ]);
}

function render() {
  const view = visibleView();
  const selected =
    state.selectedId && view.ids.has(state.selectedId)
      ? state.selectedId
      : (view.sorted[0] && view.sorted[0].run_id) || null;
  root.render(
    h(App, {
      view,
      selected,
      onSelect: (runId) => {
        state.selectedId = runId;
        render();
      },
    })
  );
}

load();
