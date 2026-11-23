# CHANGELOG

> **当前版本**：v0.2 · **对应 tag**：`v0.1.0` · **更新日期**：2026-11-23
> 本文档记录每个代码 tag 交付了什么；无 tag 的文档刷新不在此计条目。

## v0.1.0 — 2026-11-23

M0 规格与骨架。首个代码里程碑。

**新增**

- 仓库骨架：`core/` `methods/` `backends/` `runners/` `eval/` `registry/` `env/` `api/` `web/` `ci/` `tests/`，`pyproject.toml`（零第三方运行时依赖），Apache-2.0 `LICENSE`。
- `core/`：`RunRecord` schema（identity / provenance / execution / metrics / artifacts 分列）、canonical JSON 与 `config_hash` / `recipe_hash`、SQLite `RunStore`（append-only，保留 failed / interrupted）。
- `methods/`：`MethodAdapter` Protocol、`RunContext` / `MethodMeta` / `ArtifactRef`、内容寻址的 `save_artifact`。
- `runners/`：quantize → validate → evaluate → compare 最小编排；黑盒跳过 quantize；阶段失败与中断均写 Run Record。
- `ci/`：tiny 随机模型 CPU 冒烟，四阶段产出非空 Run Record 与 compare 输出。
- `tests/`：28 个 unittest，覆盖 schema、hash 稳定性、失败 / 中断保留、重跑一致、黑盒跳过 quantize。
- 文档：README / CONTRIBUTING 补正文；各文档对齐 `v0.1.0`。

**边界**

- 未实现真实量化算法、未接入 llmcompressor / llama.cpp / GPU、未产生质量指标、未启动 3B / 7B 基准、未实现 API 与 UI。
- 冒烟产物为随机权重的接线验证，不构成任何方案效果结论。
