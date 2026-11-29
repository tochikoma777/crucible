// View-data helpers shared by the panel components and their tests.
// All inputs come from the api/ JSON contract; nothing here reads a database.

export const GIB = 1024 ** 3;

export function bytesToGiB(bytes) {
  return typeof bytes === 'number' && Number.isFinite(bytes)
    ? Math.round((bytes / GIB) * 100) / 100
    : null;
}

export function groupByBackend(points) {
  const by = new Map();
  for (const point of points || []) {
    const key = point.backend || 'unknown';
    if (!by.has(key)) by.set(key, []);
    by.get(key).push(point);
  }
  return [...by.entries()].map(([backend, rows]) => ({ backend, rows }));
}

export function lineageChain(runId, byRunId) {
  const chain = [];
  let current = byRunId && byRunId[runId];
  const seen = new Set();
  while (current && !seen.has(current.run_id)) {
    chain.push(current);
    seen.add(current.run_id);
    current = current.parent_run_id ? byRunId[current.parent_run_id] : null;
  }
  return chain;
}

export function lineageDetail(record) {
  if (!record) return null;
  return {
    run_id: record.run_id,
    parent_run_id: record.parent_run_id,
    created_at: record.created_at,
    provenance: record.provenance,
    execution: record.execution,
    metrics: record.metrics,
    artifacts: record.artifacts,
  };
}

export function recoveryIndex(points) {
  const index = {};
  for (const point of points || []) {
    if (Number.isFinite(point.recovery)) index[point.run_id] = point.recovery;
  }
  return index;
}

function haystack(record) {
  const provenance = (record && record.provenance) || {};
  return [record && record.run_id, provenance.model_id, provenance.adapter_name]
    .filter(Boolean)
    .map((value) => String(value).toLowerCase());
}

export function runMatchesQuery(record, query) {
  const needle = String(query || '').trim().toLowerCase();
  if (!needle) return true;
  return haystack(record).some((value) => value.includes(needle));
}

export function filterRuns(runs, query) {
  return (runs || []).filter((record) => runMatchesQuery(record, query));
}

export function sortRuns(runs, key = 'created_at', dir = 'desc', recoveryById = {}) {
  const sign = dir === 'asc' ? 1 : -1;
  const valueOf = (record) => {
    if (key === 'recovery') {
      const value = recoveryById[record.run_id];
      return Number.isFinite(value) ? value : null;
    }
    return record.created_at || '';
  };
  return [...(runs || [])].sort((left, right) => {
    const a = valueOf(left);
    const b = valueOf(right);
    // Rows without a derived recovery always sink to the bottom.
    if (a === null && b === null) return 0;
    if (a === null) return 1;
    if (b === null) return -1;
    if (a < b) return -1 * sign;
    if (a > b) return 1 * sign;
    return String(left.run_id).localeCompare(String(right.run_id)) * sign;
  });
}

// Keep charts aligned with the visible run list (search / filters).
// Lineage keeps the full record set so parent_run_id chains still resolve.
export function scopeCharts(payload, runIds) {
  if (!payload) return payload;
  const keep = (point) => !runIds || runIds.has(point.run_id);
  const scopeBlock = (block) =>
    block ? { ...block, points: (block.points || []).filter(keep) } : block;
  return {
    ...payload,
    pareto: scopeBlock(payload.pareto),
    bitwidth: scopeBlock(payload.bitwidth),
    layer_sensitivity: scopeBlock(payload.layer_sensitivity),
  };
}

// One bar per adapter at each bitwidth; duplicate runs keep the newest sample.
export function bitwidthGroups(points) {
  const rows = (points || []).filter(
    (point) => Number.isFinite(point.bits) && Number.isFinite(point.recovery)
  );
  const bits = [...new Set(rows.map((point) => point.bits))].sort((a, b) => a - b);
  const byAdapter = new Map();
  for (const point of rows) {
    const adapter = point.adapter_name || 'unknown';
    if (!byAdapter.has(adapter)) byAdapter.set(adapter, new Map());
    const bucket = byAdapter.get(adapter);
    const previous = bucket.get(point.bits);
    if (!previous || String(point.created_at || '') >= String(previous.created_at || '')) {
      bucket.set(point.bits, point);
    }
  }
  return {
    bits,
    series: [...byAdapter.entries()].map(([adapter, bucket]) => ({
      adapter,
      data: bits.map((bit) => {
        const point = bucket.get(bit);
        return point
          ? {
              value: point.recovery,
              run_id: point.run_id,
              adapter_name: adapter,
              bits: bit,
            }
          : null;
      }),
    })),
  };
}

function layerNumber(name) {
  const match = String(name).match(/(\d+)/);
  return match ? Number(match[1]) : Number.MAX_SAFE_INTEGER;
}

export function layerShape(points) {
  const rows = (points || []).filter((row) => Number.isFinite(row.error));
  const groups = [];
  const layers = [];
  for (const row of rows) {
    const group = row.group || 'unknown';
    if (!groups.includes(group)) groups.push(group);
    if (!layers.includes(row.layer)) layers.push(row.layer);
  }
  layers.sort((a, b) => layerNumber(a) - layerNumber(b) || String(a).localeCompare(String(b)));
  const latest = new Map();
  for (const row of rows) {
    const key = groups.length <= 1 ? row.layer : `${row.group}\u0000${row.layer}`;
    const previous = latest.get(key);
    if (!previous || String(row.created_at || '') >= String(previous.created_at || '')) {
      latest.set(key, row);
    }
  }
  return {
    mode: groups.length <= 1 ? 'line' : 'heatmap',
    groups,
    layers,
    rows: [...latest.values()],
  };
}

export function quantile(values, q) {
  const sorted = (values || []).filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const position = (sorted.length - 1) * q;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) return sorted[lower];
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}
