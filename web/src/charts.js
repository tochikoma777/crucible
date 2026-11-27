// View-only React components for the four charts (design doc §6).
// React and echarts are injected so this module runs in the browser via UMD
// globals and in Node SSR component tests without a DOM or echarts.init.
// The frontend consumes only api/ JSON; it never opens SQLite directly.

import { groupByBackend, lineageChain, lineageDetail } from './data.js';

export function paretoOption(points) {
  return {
    title: { text: 'Pareto 前沿：恢复率 × 权重' },
    tooltip: { trigger: 'item' },
    legend: { data: [...new Set(points.map((p) => p.backend))] },
    grid: { left: 64, bottom: 48 },
    xAxis: { type: 'value', name: 'recovery' },
    yAxis: { type: 'value', name: 'weight_bytes' },
    series: groupByBackend(points).map(({ backend, rows }) => ({
      name: backend,
      type: 'scatter',
      data: rows.map((p) => ({
        value: [p.recovery, p.weight_bytes],
        run_id: p.run_id,
        adapter_name: p.adapter_name,
      })),
    })),
  };
}

export function bitwidthOption(points) {
  return {
    title: { text: 'bitwidth 曲线：bit × 恢复率' },
    tooltip: { trigger: 'item' },
    grid: { left: 64, bottom: 48 },
    xAxis: { type: 'value', name: 'bits' },
    yAxis: { type: 'value', name: 'recovery' },
    series: [
      {
        name: 'methods',
        type: 'line',
        data: points.map((p) => ({
          value: [p.bits, p.recovery],
          run_id: p.run_id,
          adapter_name: p.adapter_name,
        })),
      },
    ],
  };
}

export function layerOption(rows, mock = true) {
  const layers = rows.map((r) => r.layer);
  const groups = [...new Set(rows.map((r) => r.group))];
  const errors = rows
    .map((r) => r.error)
    .filter((value) => typeof value === 'number');
  return {
    title: { text: mock ? '逐层敏感度热力（mock 占位）' : '逐层敏感度热力（实测）' },
    tooltip: {},
    grid: { left: 64, bottom: 72 },
    xAxis: { type: 'category', data: layers },
    yAxis: { type: 'category', data: groups },
    // ECharts requires a visualMap for heatmap series.
    visualMap: {
      min: 0,
      max: errors.length ? Math.max(...errors) : 1,
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: 0,
    },
    series: [
      {
        type: 'heatmap',
        data: rows.map((r) => ({
          value: [layers.indexOf(r.layer), groups.indexOf(r.group), r.error],
          run_id: r.run_id,
        })),
      },
    ],
  };
}

export function createComponents({ React, echarts }) {
  const { useEffect, useRef, useState } = React;
  const h = React.createElement;

  function ChartBox({ name, option, onDrill }) {
    const ref = useRef(null);
    useEffect(() => {
      if (!ref.current || !echarts || !echarts.init) return undefined;
      const chart = echarts.init(ref.current);
      chart.setOption(option);
      if (onDrill) {
        chart.on('click', (params) => {
          const runId = params && params.data && params.data.run_id;
          if (runId) onDrill(runId);
        });
      }
      return () => chart.dispose();
    }, [name, option, onDrill]);
    return h('div', { ref, className: 'chart', 'data-chart': name });
  }

  function ParetoChart({ data, onDrill }) {
    const points = (data && data.points) || [];
    return h('section', { className: 'panel' }, [
      h('h2', { key: 'title' }, 'Pareto 前沿'),
      h('p', { key: 'note' }, (data && data.note) || ''),
      h(ChartBox, {
        key: 'chart',
        name: 'pareto',
        option: paretoOption(points),
        onDrill,
      }),
    ]);
  }

  function BitwidthChart({ data, onDrill }) {
    const points = (data && data.points) || [];
    return h('section', { className: 'panel' }, [
      h('h2', { key: 'title' }, 'bitwidth 曲线'),
      h('p', { key: 'note' }, (data && data.note) || ''),
      h(ChartBox, {
        key: 'chart',
        name: 'bitwidth',
        option: bitwidthOption(points),
        onDrill,
      }),
    ]);
  }

  function LayerSensitivityChart({ data, onDrill }) {
    const rows = (data && data.points) || [];
    const mock = !data || data.mock !== false;
    const warning = data && data.warning;
    return h('section', { className: 'panel' }, [
      h('h2', { key: 'title' }, '逐层敏感度热力'),
      h(
        'p',
        { key: 'source', 'data-testid': 'layer-source' },
        mock ? 'mock 占位' : '实测（relative_hidden_state_change）'
      ),
      warning ? h('p', { key: 'warning', className: 'warning' }, warning) : null,
      h(ChartBox, {
        key: 'chart',
        name: 'layer-sensitivity',
        option: layerOption(rows, mock),
        onDrill,
      }),
    ]);
  }

  function LineagePanel({ data, selectedId, onSelect }) {
    const byRunId = (data && data.by_run_id) || {};
    const ids = Object.keys(byRunId);
    const [internal, setInternal] = useState(ids[0] || null);
    const current = selectedId || internal;
    const chain = lineageChain(current, byRunId);
    const detail = lineageDetail(byRunId[current]);
    return h('section', { className: 'panel' }, [
      h('h2', { key: 'title' }, 'Run 血缘'),
      h(
        'ul',
        { key: 'list', className: 'run-list' },
        ids.map((id) =>
          h(
            'li',
            { key: id },
            h(
              'button',
              {
                type: 'button',
                'data-run-id': id,
                onClick: () => {
                  setInternal(id);
                  if (onSelect) onSelect(id);
                },
              },
              `${byRunId[id].provenance.adapter_name} · ${id.slice(0, 8)}`
            )
          )
        )
      ),
      h('p', { key: 'chain' }, `血缘链：${chain.map((r) => r.run_id.slice(0, 8)).join(' → ')}`),
      detail
        ? h(
            'pre',
            { key: 'detail', 'data-testid': 'lineage-detail' },
            JSON.stringify(detail, null, 2)
          )
        : h('p', { key: 'empty' }, '暂无 Run Record'),
    ]);
  }

  return {
    ParetoChart,
    BitwidthChart,
    LayerSensitivityChart,
    LineagePanel,
  };
}
