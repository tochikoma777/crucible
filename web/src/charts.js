// View-only React components for the four charts (design doc §6).
// React and echarts are injected so this module runs in the browser via UMD
// globals and in Node SSR component tests without a DOM or echarts.init.
// The frontend consumes only api/ JSON; it never opens SQLite directly.

import {
  bitwidthGroups,
  bytesToGiB,
  groupByBackend,
  layerShape,
  lineageChain,
  lineageDetail,
  quantile,
} from './data.js';

const EMPTY_POINTS = '暂无可画点：需要至少一条 evaluate / succeeded 且含 PPL 的 Run。';

const PALETTES = {
  light: {
    text: '#1c2430',
    muted: '#5b6675',
    line: '#d9dee6',
    split: '#eef1f5',
    tooltip: '#ffffff',
  },
  dark: {
    text: '#e6edf3',
    muted: '#9aa7b4',
    line: '#2c3542',
    split: '#232c38',
    tooltip: '#161d26',
  },
};

function palette(theme) {
  return PALETTES[theme === 'dark' ? 'dark' : 'light'];
}

function tooltipHtml(lines) {
  return lines.filter(Boolean).join('<br/>');
}

function tooltipOf(colors, formatter) {
  return {
    trigger: 'item',
    formatter,
    backgroundColor: colors.tooltip,
    borderColor: colors.line,
    textStyle: { color: colors.text },
  };
}

function axisOf(colors) {
  return {
    axisLabel: { color: colors.muted },
    nameTextStyle: { color: colors.muted },
    axisLine: { lineStyle: { color: colors.line } },
    splitLine: { lineStyle: { color: colors.split } },
  };
}

export function paretoOption(points, theme = 'light') {
  const colors = palette(theme);
  const rows = (points || []).filter(
    (point) => Number.isFinite(point.recovery) && Number.isFinite(point.weight_bytes)
  );
  if (!rows.length) return null;
  const maxRecovery = Math.max(...rows.map((point) => point.recovery));
  const xMax = maxRecovery > 1 ? Math.ceil(maxRecovery * 10) / 10 : 1.1;
  return {
    textStyle: { color: colors.text },
    tooltip: tooltipOf(colors, (params) => {
      const point = params.data || {};
      const [recovery, gib] = point.value || [];
      return tooltipHtml([
        `<b>${point.adapter_name || 'unknown'}</b>`,
        `恢复率 ${Number(recovery).toFixed(4)}`,
        `权重 ${Number(gib).toFixed(2)} GiB`,
        `run ${String(point.run_id || '').slice(0, 8)}`,
      ]);
    }),
    legend: { top: 0, type: 'scroll', textStyle: { color: colors.muted } },
    grid: { left: 12, right: 20, top: 44, bottom: 24, containLabel: true },
    xAxis: { type: 'value', min: 0, max: xMax, interval: 0.2, ...axisOf(colors) },
    yAxis: {
      type: 'value',
      min: 0,
      axisLabel: { color: colors.muted, formatter: '{value} GiB' },
      nameTextStyle: { color: colors.muted },
      axisLine: { lineStyle: { color: colors.line } },
      splitLine: { lineStyle: { color: colors.split } },
    },
    series: groupByBackend(rows).map(({ backend, rows: groupRows }) => ({
      name: backend,
      type: 'scatter',
      symbolSize: 13,
      emphasis: { focus: 'series' },
      data: groupRows.map((point) => ({
        value: [point.recovery, bytesToGiB(point.weight_bytes)],
        run_id: point.run_id,
        adapter_name: point.adapter_name,
      })),
    })),
  };
}

export function bitwidthOption(points, theme = 'light') {
  const colors = palette(theme);
  const { bits, series } = bitwidthGroups(points);
  if (!bits.length || !series.length) return null;
  const maxRecovery = Math.max(
    1,
    ...series.flatMap((item) => item.data.filter(Boolean).map((point) => point.value))
  );
  return {
    textStyle: { color: colors.text },
    tooltip: tooltipOf(colors, (params) => {
      const point = params.data || {};
      if (!point || point.value == null) return '';
      return tooltipHtml([
        `<b>${point.adapter_name || params.seriesName || 'unknown'}</b>`,
        `${point.bits} bit · 恢复率 ${Number(point.value).toFixed(4)}`,
        `run ${String(point.run_id || '').slice(0, 8)}`,
      ]);
    }),
    legend: { top: 0, type: 'scroll', textStyle: { color: colors.muted } },
    grid: { left: 12, right: 20, top: 44, bottom: 24, containLabel: true },
    xAxis: {
      type: 'category',
      data: bits.map(String),
      axisLabel: { color: colors.muted, formatter: '{value} bit' },
      axisLine: { lineStyle: { color: colors.line } },
    },
    yAxis: {
      type: 'value',
      min: 0,
      max: Math.max(1.1, maxRecovery + 0.1),
      ...axisOf(colors),
    },
    series: series.map(({ adapter, data }) => ({
      name: adapter,
      type: 'bar',
      barMaxWidth: 42,
      emphasis: { focus: 'series' },
      data,
    })),
  };
}

export function layerOption(rows, mock = true, theme = 'light') {
  const colors = palette(theme);
  const shape = layerShape(rows);
  if (!shape.rows.length) return null;
  if (shape.mode === 'line') {
    const byLayer = new Map(shape.rows.map((row) => [row.layer, row]));
    const data = shape.layers
      .map((layer) => byLayer.get(layer))
      .filter(Boolean)
      .map((row) => ({ value: row.error, run_id: row.run_id, layer: row.layer }));
    return {
      textStyle: { color: colors.text },
      tooltip: tooltipOf(colors, (params) => {
        const point = params.data || {};
        return tooltipHtml([
          `层 ${point.layer || params.name}`,
          `相对误差 ${Number(point.value).toFixed(4)}`,
          `run ${String(point.run_id || '').slice(0, 8)}`,
        ]);
      }),
      grid: { left: 12, right: 20, top: 16, bottom: 24, containLabel: true },
      xAxis: {
        type: 'category',
        data: shape.layers,
        axisLabel: { color: colors.muted },
        axisLine: { lineStyle: { color: colors.line } },
      },
      yAxis: { type: 'value', scale: true, ...axisOf(colors) },
      series: [
        {
          type: 'line',
          symbolSize: 5,
          smooth: false,
          lineStyle: { width: 2 },
          areaStyle: { opacity: 0.12 },
          data,
        },
      ],
    };
  }

  const errors = shape.rows.map((row) => row.error);
  let min = quantile(errors, 0.05);
  let max = quantile(errors, 0.95);
  if (min === null || max === null) {
    min = 0;
    max = 1;
  }
  if (min === max) max = min + 1e-6;
  const groupIndex = new Map(shape.groups.map((group, index) => [group, index]));
  const layerIndex = new Map(shape.layers.map((layer, index) => [layer, index]));
  return {
    textStyle: { color: colors.text },
    tooltip: tooltipOf(colors, (params) => {
      const point = params.data || {};
      const [layer, group, error] = point.value || [];
      return tooltipHtml([
        `<b>${shape.groups[group] || 'unknown'}</b>`,
        `层 ${shape.layers[layer] || layer}`,
        `相对误差 ${Number(error).toFixed(4)}`,
        `run ${String(point.run_id || '').slice(0, 8)}`,
      ]);
    }),
    grid: { left: 12, right: 20, top: 16, bottom: 72, containLabel: true },
    xAxis: {
      type: 'category',
      data: shape.layers,
      axisLabel: { color: colors.muted },
      axisLine: { lineStyle: { color: colors.line } },
    },
    yAxis: {
      type: 'category',
      data: shape.groups,
      axisLabel: { color: colors.muted },
      axisLine: { lineStyle: { color: colors.line } },
    },
    // 5%–95% quantile colour scale keeps one extreme layer from washing out the rest.
    visualMap: {
      min,
      max,
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: 0,
      text: ['高', '低'],
      textStyle: { color: colors.muted },
      formatter: (value) => Number(value).toFixed(2),
      inRange: { color: ['#e8f2fb', '#6aa6d8', '#1f4e79'] },
    },
    series: [
      {
        type: 'heatmap',
        data: shape.rows.map((row) => ({
          value: [layerIndex.get(row.layer), groupIndex.get(row.group), row.error],
          run_id: row.run_id,
        })),
      },
    ],
  };
}

export function createComponents({ React, echarts }) {
  const { useEffect, useRef, useState } = React;
  const h = React.createElement;

  function ChartBox({ name, option, onDrill }) {
    const elementRef = useRef(null);
    const chartRef = useRef(null);
    const drillRef = useRef(onDrill);
    drillRef.current = onDrill;

    useEffect(() => {
      if (!elementRef.current || !echarts || !echarts.init) return undefined;
      const chart = echarts.init(elementRef.current);
      chartRef.current = chart;
      chart.on('click', (params) => {
        const runId = params && params.data && params.data.run_id;
        if (runId && drillRef.current) drillRef.current(runId);
      });
      let observer;
      if (typeof ResizeObserver !== 'undefined') {
        observer = new ResizeObserver(() => chart.resize());
        observer.observe(elementRef.current);
      }
      return () => {
        if (observer) observer.disconnect();
        chart.dispose();
        chartRef.current = null;
      };
    }, []);

    useEffect(() => {
      if (chartRef.current && option) chartRef.current.setOption(option, true);
    }, [option]);

    return h('div', { ref: elementRef, className: 'chart', 'data-chart': name });
  }

  function EmptyChart({ name, text }) {
    return h('div', { className: 'chart-empty', 'data-chart-empty': name }, text || EMPTY_POINTS);
  }

  function pointHint(count) {
    return count === 1
      ? h('p', { key: 'hint', className: 'hint' }, '仅 1 个数据点，趋势不可判定。')
      : null;
  }

  function ParetoChart({ data, onDrill, theme }) {
    const points = ((data && data.points) || []).filter(
      (point) => Number.isFinite(point.recovery) && Number.isFinite(point.weight_bytes)
    );
    const option = paretoOption(points, theme);
    return h('section', { className: 'panel' }, [
      h('h2', { key: 'title' }, 'Pareto 前沿'),
      h('p', { key: 'note', className: 'note' }, (data && data.note) || ''),
      pointHint(points.length),
      option
        ? h(ChartBox, { key: 'chart', name: 'pareto', option, onDrill })
        : h(EmptyChart, { key: 'empty', name: 'pareto' }),
    ]);
  }

  function BitwidthChart({ data, onDrill, theme }) {
    const points = (data && data.points) || [];
    const option = bitwidthOption(points, theme);
    return h('section', { className: 'panel' }, [
      h('h2', { key: 'title' }, 'bitwidth 曲线'),
      h('p', { key: 'note', className: 'note' }, (data && data.note) || ''),
      pointHint(points.length),
      option
        ? h(ChartBox, { key: 'chart', name: 'bitwidth', option, onDrill })
        : h(EmptyChart, { key: 'empty', name: 'bitwidth' }),
    ]);
  }

  function LayerSensitivityChart({ data, onDrill, theme }) {
    const rows = (data && data.points) || [];
    const mock = !data || data.mock !== false;
    const warning = data && data.warning;
    const option = layerOption(rows, mock, theme);
    return h('section', { className: 'panel wide' }, [
      h('h2', { key: 'title' }, '逐层敏感度'),
      h(
        'p',
        { key: 'source', className: 'note', 'data-testid': 'layer-source' },
        mock ? 'mock 占位' : '实测（relative_hidden_state_change）'
      ),
      warning ? h('p', { key: 'warning', className: 'warning' }, warning) : null,
      option
        ? h(ChartBox, {
            key: 'chart',
            name: 'layer-sensitivity',
            option,
            onDrill,
          })
        : h(EmptyChart, {
            key: 'empty',
            name: 'layer-sensitivity',
            text: warning || '暂无逐层诊断数据。',
          }),
    ]);
  }

  function LineagePanel({ data, selectedId, runIds, onSelect }) {
    const byRunId = (data && data.by_run_id) || {};
    const ids = Array.isArray(runIds) ? runIds : Object.keys(byRunId);
    const [internal, setInternal] = useState(ids[0] || null);
    const current =
      (selectedId && byRunId[selectedId] && selectedId) ||
      (ids.includes(internal) ? internal : ids[0]) ||
      null;
    const chain = lineageChain(current, byRunId);
    const detail = lineageDetail(byRunId[current]);
    return h('section', { className: 'panel' }, [
      h('h2', { key: 'title' }, 'Run 血缘'),
      ids.length
        ? h(
            'ul',
            { key: 'list', className: 'run-list' },
            ids.map((id) => {
              const record = byRunId[id] || {};
              const provenance = record.provenance || {};
              const execution = record.execution || {};
              return h(
                'li',
                { key: id },
                h(
                  'button',
                  {
                    type: 'button',
                    'data-run-id': id,
                    'aria-pressed': id === current ? 'true' : 'false',
                    onClick: () => {
                      setInternal(id);
                      if (onSelect) onSelect(id);
                    },
                  },
                  [
                    h(
                      'span',
                      { key: 'adapter', className: 'run-adapter' },
                      provenance.adapter_name || 'unknown'
                    ),
                    h(
                      'span',
                      { key: 'meta', className: 'run-meta' },
                      `${execution.stage || '—'} · ${execution.status || '—'} · ${id.slice(0, 8)}`
                    ),
                  ]
                )
              );
            })
          )
        : h('p', { key: 'empty', className: 'empty' }, '当前筛选下没有 Run。'),
      chain.length
        ? h(
            'p',
            { key: 'chain', className: 'note' },
            `血缘链：${chain.map((record) => record.run_id.slice(0, 8)).join(' → ')}`
          )
        : null,
      detail
        ? h(
            'pre',
            { key: 'detail', 'data-testid': 'lineage-detail' },
            JSON.stringify(detail, null, 2)
          )
        : h('p', { key: 'no-detail', className: 'empty' }, '暂无 Run Record'),
    ]);
  }

  return {
    ParetoChart,
    BitwidthChart,
    LayerSensitivityChart,
    LineagePanel,
  };
}
