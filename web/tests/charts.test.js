// Component-level tests: no browser, no echarts.init, no database.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import React from 'react';
import server from 'react-dom/server';
import { createComponents, layerOption } from '../src/charts.js';
import { groupByBackend, lineageChain, lineageDetail } from '../src/data.js';

const { renderToStaticMarkup } = server;
const mock = JSON.parse(
  readFileSync(new URL('../mock/charts.json', import.meta.url), 'utf8')
);
const E = createComponents({ React, echarts: null });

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

test('逐层热力 option 必须带 visualMap（ECharts 硬性要求）', () => {
  const option = layerOption(mock.layer_sensitivity.points);
  assert.ok(option.visualMap, 'heatmap 缺 visualMap 时 ECharts 会抛错');
  assert.equal(option.series[0].type, 'heatmap');
  assert.ok(option.visualMap.max >= 0);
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
  assert.equal(option.series[0].data[0].run_id, 'real-run');
  assert.deepEqual(option.series[0].data[0].value, [0, 0, 0.2]);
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
