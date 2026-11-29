// Component-level tests: no browser, no echarts.init, no database.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import React from 'react';
import server from 'react-dom/server';
import {
  bitwidthOption,
  createComponents,
  layerOption,
  paretoOption,
} from '../src/charts.js';
import {
  bitwidthGroups,
  bytesToGiB,
  filterRuns,
  groupByBackend,
  layerShape,
  lineageChain,
  lineageDetail,
  scopeCharts,
  sortRuns,
} from '../src/data.js';

const { renderToStaticMarkup } = server;
const mock = JSON.parse(
  readFileSync(new URL('../mock/charts.json', import.meta.url), 'utf8')
);
const E = createComponents({ React, echarts: null });
const mockRuns = Object.values(mock.lineage.by_run_id);

test('四类图用 mock 数据可渲染（组件级）', () => {
  const html = renderToStaticMarkup(
    React.createElement('main', null, [
      React.createElement(E.ParetoChart, { key: 'p', data: mock.pareto }),
      React.createElement(E.BitwidthChart, { key: 'b', data: mock.bitwidth }),
      React.createElement(E.LayerSensitivityChart, {
        key: 'l',
        data: mock.layer_sensitivity,
      }),
      React.createElement(E.LineagePanel, { key: 'r', data: mock.lineage }),
    ])
  );
  assert.match(html, /data-chart="pareto"/);
  assert.match(html, /data-chart="bitwidth"/);
  assert.match(html, /data-chart="layer-sensitivity"/);
  assert.match(html, /Run 血缘/);
  assert.match(html, /Pareto 前沿/);
  assert.match(html, /bitwidth 曲线/);
});

test('逐层敏感度 mock 必须显式标记，不能冒充实测', () => {
  const html = renderToStaticMarkup(
    React.createElement(E.LayerSensitivityChart, {
      data: mock.layer_sensitivity,
    })
  );
  assert.equal(mock.layer_sensitivity.mock, true);
  assert.match(html, /mock 占位/);
  assert.match(html, /layer_error 尚无真值/);
});

test('逐层单 adapter 用折线，不再压成一行热力', () => {
  const option = layerOption(mock.layer_sensitivity.points);
  assert.equal(option.series[0].type, 'line');
  assert.equal(option.series[0].data.length, 2);
  assert.deepEqual(option.xAxis.data, ['q_proj', 'v_proj']);
});

test('逐层多 adapter 用热力，色标按 5%–95% 分位裁剪极值', () => {
  const rows = [
    { run_id: 'a', layer: 'L1', group: 'g1', error: 0.1 },
    { run_id: 'a', layer: 'L2', group: 'g1', error: 0.2 },
    { run_id: 'b', layer: 'L1', group: 'g2', error: 9.0 },
    { run_id: 'b', layer: 'L2', group: 'g2', error: 0.3 },
  ];
  const shape = layerShape(rows);
  assert.equal(shape.mode, 'heatmap');
  assert.deepEqual(shape.groups, ['g1', 'g2']);
  assert.deepEqual(shape.layers, ['L1', 'L2']);
  const option = layerOption(rows);
  assert.equal(option.series[0].type, 'heatmap');
  assert.ok(option.visualMap.max < 9.0, '极端层不应决定色标最大值');
  assert.deepEqual(option.series[0].data[0].value, [0, 0, 0.1]);
});

test('逐层敏感度真值渲染为实测且可下钻到 run', () => {
  const real = {
    points: [
      { run_id: 'real-run', layer: 'L1', group: 'llmcompressor-w4a16-gptq', error: 0.2 },
      { run_id: 'real-run', layer: 'L2', group: 'llmcompressor-w4a16-gptq', error: 0.4 },
    ],
    mock: false,
    warning: null,
    metric: 'relative_hidden_state_change',
  };
  const html = renderToStaticMarkup(
    React.createElement(E.LayerSensitivityChart, { data: real })
  );
  assert.match(html, /实测/);
  assert.doesNotMatch(html, /mock 占位/);
  const option = layerOption(real.points, false);
  assert.equal(option.series[0].type, 'line');
  assert.equal(option.series[0].data[0].run_id, 'real-run');
  assert.equal(option.series[0].data[0].value, 0.2);
});

test('点图下钻数据通路：选中的 run 显示完整血缘', () => {
  const html = renderToStaticMarkup(
    React.createElement(E.LineagePanel, {
      data: mock.lineage,
      selectedId: 'mock-rtn',
    })
  );
  assert.match(html, /data-run-id="mock-rtn"/);
  assert.match(html, /data-testid="lineage-detail"/);
  assert.match(html, /provenance/);
  assert.match(html, /db894eff/);
  assert.match(html, /血缘链：mock-rtn/);
});

test('Pareto 按 backend 分组，CPU/GPU 不混在一组', () => {
  const groups = groupByBackend(mock.pareto.points);
  assert.deepEqual(
    groups.map((g) => g.backend).sort(),
    ['llmcompressor', 'prebuilt']
  );
  assert.equal(groups.find((g) => g.backend === 'prebuilt').rows.length, 1);
  assert.equal(groups.find((g) => g.backend === 'llmcompressor').rows.length, 2);
});

test('血缘链沿 parent_run_id 回溯', () => {
  const chain = lineageChain('mock-rtn', mock.lineage.by_run_id);
  assert.deepEqual(
    chain.map((r) => r.run_id),
    ['mock-rtn', 'mock-fp16']
  );
  assert.equal(lineageDetail(null), null);
});

test('Pareto y 轴换算为 GiB，tooltip 带 adapter 与 run_id', () => {
  const option = paretoOption(mock.pareto.points);
  assert.equal(option.yAxis.axisLabel.formatter, '{value} GiB');
  const first = option.series[0].data[0];
  assert.ok(first.value[1] > 1 && first.value[1] < 10);
  assert.equal(first.adapter_name, 'prebuilt-fp16');
  assert.equal(first.run_id, 'mock-fp16');
  assert.ok(option.legend.top < option.grid.top, '图例不能压住绘图区');
});

test('bitwidth 用类别轴按 bit 分组，避免 0–18 空白', () => {
  const option = bitwidthOption(mock.bitwidth.points);
  assert.equal(option.xAxis.type, 'category');
  assert.deepEqual(option.xAxis.data, ['4', '16']);
  assert.ok(option.series.length >= 2);
});

test('同 adapter 同 bit 去重保留最新样本', () => {
  const rows = [
    { adapter_name: 'a', bits: 4, recovery: 0.1, created_at: '2026-01-01' },
    { adapter_name: 'a', bits: 4, recovery: 0.2, created_at: '2026-01-02' },
    { adapter_name: 'b', bits: 8, recovery: 0.9, created_at: '2026-01-01' },
  ];
  const { bits, series } = bitwidthGroups(rows);
  assert.deepEqual(bits, [4, 8]);
  const a = series.find((item) => item.adapter === 'a');
  assert.equal(a.data[0].value, 0.2);
});

test('搜索覆盖 run_id / 模型 / adapter，空白返回全部', () => {
  assert.deepEqual(
    filterRuns(mockRuns, 'qwen').map((r) => r.run_id),
    ['mock-fp16', 'mock-rtn']
  );
  assert.deepEqual(
    filterRuns(mockRuns, 'RTN').map((r) => r.run_id),
    ['mock-rtn']
  );
  assert.equal(filterRuns(mockRuns, '   ').length, 2);
  assert.equal(filterRuns(mockRuns, 'no-such-run').length, 0);
});

test('排序按创建时间 / 恢复率升降序，缺恢复率的行沉底', () => {
  const runs = [
    ...mockRuns,
    {
      run_id: 'mock-quantize',
      created_at: '2026-11-25T00:00:02.000000+00:00',
      provenance: { model_id: 'Qwen/Qwen2.5-3B-Instruct', adapter_name: 'llmcompressor-w4a16-rtn' },
      execution: { stage: 'quantize', status: 'succeeded' },
    },
  ];
  const asc = sortRuns(runs, 'created_at', 'asc');
  assert.deepEqual(asc.map((r) => r.run_id), ['mock-fp16', 'mock-rtn', 'mock-quantize']);
  const desc = sortRuns(runs, 'created_at', 'desc');
  assert.deepEqual(desc.map((r) => r.run_id), ['mock-quantize', 'mock-rtn', 'mock-fp16']);
  const byRecovery = sortRuns(runs, 'recovery', 'desc', { 'mock-fp16': 1.0, 'mock-rtn': 0.725 });
  assert.deepEqual(byRecovery.map((r) => r.run_id), ['mock-fp16', 'mock-rtn', 'mock-quantize']);
  assert.deepEqual(runs.map((r) => r.run_id).slice(0, 2), ['mock-fp16', 'mock-rtn']);
});

test('搜索/筛选后图表点按可见 run 收敛，血缘仍保留全量', () => {
  const scoped = scopeCharts(mock, new Set(['mock-rtn']));
  assert.deepEqual(scoped.pareto.points.map((p) => p.run_id), ['mock-rtn']);
  assert.deepEqual(scoped.bitwidth.points.map((p) => p.run_id), ['mock-rtn']);
  assert.equal(Object.keys(scoped.lineage.by_run_id).length, 2);
});

test('空态与单点降级都有明确提示，不出现空白图', () => {
  assert.equal(paretoOption([]), null);
  assert.equal(bitwidthOption([]), null);
  assert.equal(layerOption([]), null);
  const empty = renderToStaticMarkup(
    React.createElement(E.ParetoChart, { data: { points: [] } })
  );
  assert.match(empty, /data-chart-empty="pareto"/);
  assert.match(empty, /暂无可画点/);
  const single = renderToStaticMarkup(
    React.createElement(E.ParetoChart, {
      data: { points: [mock.pareto.points[0]] },
    })
  );
  assert.match(single, /仅 1 个数据点/);
});

test('字节换算为 GiB 保留两位', () => {
  assert.equal(bytesToGiB(1073741824), 1);
  assert.equal(bytesToGiB(6183464935), 5.76);
  assert.equal(bytesToGiB(null), null);
});
