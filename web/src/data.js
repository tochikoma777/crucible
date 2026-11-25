// View-data helpers shared by the panel components and their tests.
// All inputs come from the api/ JSON contract; nothing here reads a database.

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
