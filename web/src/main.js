// Browser entry. Fetches only the api/ JSON contract; no SQLite access here.
import { createComponents } from './charts.js';

const API = window.CRUCIBLE_API || 'http://localhost:8000';
const h = window.React.createElement;
const { ParetoChart, BitwidthChart, LayerSensitivityChart, LineagePanel } =
  createComponents({ React: window.React, echarts: window.echarts });
const root = window.ReactDOM.createRoot(document.getElementById('app'));

function render(data, selectedId) {
  const drill = (id) => render(data, id);
  root.render(
    h('main', null, [
      h('h1', { key: 'title' }, 'Crucible · 量化对比面板'),
      h(ParetoChart, { key: 'pareto', data: data.pareto, onDrill: drill }),
      h(BitwidthChart, { key: 'bitwidth', data: data.bitwidth, onDrill: drill }),
      h(LayerSensitivityChart, {
        key: 'layer',
        data: data.layer_sensitivity,
        onDrill: drill,
      }),
      h(LineagePanel, {
        key: 'lineage',
        data: data.lineage,
        selectedId,
        onSelect: drill,
      }),
    ])
  );
}

fetch(`${API}/charts`)
  .then((response) => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  })
  .then((data) => render(data))
  .catch((error) => {
    document.getElementById('app').textContent = `加载失败：${error.message}`;
  });
