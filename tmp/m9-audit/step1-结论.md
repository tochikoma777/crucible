# 步骤 1 · 复跑基线结论（M9）

> 2026-11-29 · 所有命令原样执行，输出落盘本目录。任一失败即停下上报——本次全部通过。

| 项 | 命令 / 来源 | 结果 | 证据文件 |
|---|---|---|---|
| 系统 python 全测 | `python3 -m unittest discover -s tests -t . -v` | 153 tests，OK（skipped=5），3.036s | `unittest-system.txt` |
| venv 全测 | `.venv/bin/python -m unittest discover -s tests -t . -v` | 153 tests，OK（skipped=1），8.735s | `unittest-venv.txt` |
| 前端测试 | `cd web && npm test` | 7/7，0.19s | `npm-test.txt` |
| CPU 四阶段冒烟 | `python3 -m ci.tiny_model --workdir tmp/m9-audit/smoke --seed 7 --samples 64` | 4 条 Run，quantize/validate/evaluate/compare 各 1 条 succeeded | `smoke.txt`、`smoke-db-check.txt` |
| 恢复率门禁 | `python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json` | 4 row(s) OK | `recovery-gate.txt` |
| API 三端点 | uvicorn api.app:app（默认库 + M7 真值库各一次） | `/runs` 200、`/runs/{run_id}` 200、`/charts` 200 | `api-runs.json`、`api-run-detail.json`、`api-charts*.json`、`api-verify.txt` |
| 视图字段 | `/charts` 结构 | pareto 4 点（recovery/weight_bytes/group_by=backend）、bitwidth、layer_sensitivity（M7 库 36 真值点，mock=false，可下钻 run_id）、lineage | `api-charts-fields.txt`、`api-layer-verify.txt` |
| schema 封闭 | `RunRecord.from_dict(...).validate()` | 顶层未知 key 拒绝（SchemaError）、metrics 层 `score` 拒绝（SchemaError）；quality/efficiency/diagnostic 为开放 dict（设计） | `invariants-schema.txt` |
| canonical hash 幂等 | `canonical_json()` | OK | `invariants-schema.txt` |
| 派生字段不写回 | 真实 Run Record | `quality.recovery` 无存储字段、`scheme` 无存储字段 | `invariants-schema.txt` |
| 失败 Run 保留 | 全部 RunStore 统计 | 193 条 Run，其中 failed 13 条、interrupted 0 条，全部保留 | `invariants-store.txt` |
| 社区结果隔离 | RunStore 按 run_id 扫描 | 含 community 的记录 0 条 | `invariants-store.txt` |
| M2 数字 | `runs/m2-methods/crucible.db` | PPL 11.131953 / 15.355321 / 11.802405 / 11.626611 与数据源手册 §8 一致 | `m2-ppl-check.txt` |
| M7 数字 | `runs/m6/wikitext2-seed7/crucible.db` | run `7e03c6c47c05876c74cb0743`，PPL 11.627836，36 层 layer_error，范围 0.264659–19.305201，baseline_free=true | `m7-layer-check.txt` |
| M8 数字 | `runs/m8-cloud/crucible.db`、`runs/m8-3b-noload/crucible.db` | 7B FP16 9.481525 / RTN 10.224154 / GPTQ 9.930331 / AWQ 9.897298 / GPTQ-g64 9.871410；3B 对照 11.132797 / 15.356431 / 11.685955，与数据源手册 §13 一致 | `m8-ppl-check.txt` |

## 步骤 1 发现（供步骤 3/4 汇总）

1. API 默认库为 M2（`runs/m2-methods/crucible.db`），其 `/charts` 的 `layer_sensitivity` 回退 mock 时 warning 文案为「待 M4/M5 采集」——M7 已采集逐层真值，文案过时，属可刷新的表述而非功能错误。指向 M7 库时 36 真值点、mock=false、可下钻，功能正确。
2. `docs/状态.md` §5 恢复流程第 68 行仍写「当前为 `任务卡/任务卡-阶段十-M8-7B云端白盒评测.md`」，与现行 M9 卡不一致，步骤 4 文档核对需列入。
3. HEAD 提交 `4aa018b` 标题「结项总结报告归入验收报告目录」，实际只改了 M9 任务卡 6 行（明确落盘位置）；仓库中尚无 `结项总览.md`，步骤 5 仍需新建。
