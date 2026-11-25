# CHANGELOG

> **当前版本**：v0.6 · **对应 tag**：`v0.5.0` · **更新日期**：2026-11-25
> 本文档记录每个代码 tag 交付了什么；无 tag 的文档刷新不在此计条目。

## v0.5.0 — 2026-11-25

M4 扩展与 CI。第五个代码里程碑。

**新增**

- `backends/llmcompressor.py`：`algorithm=awq` 第三个白盒方法，adapter 名 `llmcompressor-w4a16-awq`；llmcompressor 0.15 拆为 `transform.AWQModifier` + `QuantizationModifier(scheme="W4A16_ASYM")`，与 RTN / GPTQ 的 config_hash 区分。
- `ci/m2_methods.py`：`--method awq`；compare 允许独立 workdir 只有 baseline + 已跑方法；M2 的 RTN / GPTQ 路径不变。
- `ci/plugin_template/`：一个贡献 = 一个实现 `MethodAdapter` 的 Python 文件 + recipe + 冒烟测试；`tests/test_plugin_template.py` 验证四阶段跑通、内容寻址与 CLI。
- `ci/recovery_gate.py` + `tests/fixtures/recovery_matrix.json` + `.github/workflows/pr-smoke.yml`：PR 跑 stdlib 全量 + tiny 冒烟 + 恢复率门禁；门禁默认只验数据完整性，`--min-recovery` 可选阈值，失败输出含 matrix 路径与 run_id。
- `api/report.py`：从 `RunStore` 导出方法 × 指标矩阵与 Run 血缘（recipe / config hash、环境 digest、校准集、seed、指标、产物路径），Markdown / JSON 两种输出；前端不读 SQLite 原始表的口径不变。
- 测试：87 个 unittest（原 64 + 23），前端 `npm test` 仍 6/6。

**实测**

- AWQ（Qwen2.5-3B-Instruct `aa8e7253…`，同 M2 协议）：PPL **12.0755**、恢复率 **0.9219**、权重 2,075,838,526 B（1.93 GiB）、峰值显存 6,641,703,424 B（6.18 GiB）、量化 2091.7 s（约 35 min）；5 条 Run 全部 succeeded，证据在 `runs/m4-awq/`。
- 结论：AWQ 高于 RTN 0.725，但未改善 M2 的 GPTQ 0.9432（g128）/ 0.9575（g64）。
- 门禁在 fixture 与真实 M4 矩阵均 PASS；PR 三步（全量 / 冒烟 / 门禁）本地实跑通过。
- 测试：87 unittest（stdlib 4 skip / `.venv` 1 GPU skip）+ 前端 6/6；覆盖率未采集 ⚠️。

**边界**

- AWQ 用 llmcompressor 0.15 官方两步配方（ASYM），与 RTN / GPTQ 的 symmetric W4A16 有 scheme 差异；对比结论须写明。
- 峰值显存仍是 HF 反量化足迹，不代表 4-bit kernel；效率受 CPU offload 影响，只作量级参考。
- 未开始：7B 正式评测、vLLM kernel、多数据集 / 多 seed、GGUF 生产、英文 README、社区结果 schema；逐层敏感度真值仍未采集（mock 标 ⚠️）。

## v0.4.0 — 2026-11-25

M3 面板首版。第四个代码里程碑。

**新增**

- `api/contract.py`：L4 Run Record 原样输出的 JSON 契约；恢复率经 `eval/recovery.py` 从真实 PPL 派生，bitwidth 从 `adapter_name` 派生；视图字段不写回 schema，前端不读 SQLite 原始表。
- `api/app.py`：FastAPI 端点 `GET /runs`、`GET /runs/{run_id}`、`GET /charts`，经 `RunStore.list_runs` / `get` 读取；`CRUCIBLE_DB` 或 `?db=` 选库；无鉴权 / 多用户。
- `web/`：React + ECharts 四类图（Pareto 按 `execution.backend` 分组、bitwidth、逐层敏感度 mock 标 ⚠️、Run 血缘）与点图下钻；零构建（UMD + ESM），`npm test` 6 项组件级测试。
- `requirements-web.txt`：锁定 fastapi 0.165.0 / uvicorn 0.54.0 / httpx 0.28.1；`web/package.json` 锁定 react 18.3.1 / react-dom 18.3.1 / echarts 6.1.0。
- `tests/test_api.py`（stdlib 契约）+ `tests/test_api_http.py`（`.venv` 端点）；64 个 unittest（原 57 + 7）。

**实测**

- uvicorn 实跑：`GET /runs` 200 / 11 条，`GET /charts` 200 / 4 点，恢复率 `[1.0, 0.7250, 0.9432, 0.9575]`，与 M2 矩阵一致。
- M2 真实数据喂前端渲染四类图通过；ECharts SVG：pareto 10000 B / bitwidth 7907 B / 热力图 14807 B。
- 测试：64 unittest（stdlib 4 skip / `.venv` 1 GPU skip；GPU 开关 1 通过）+ 前端 6/6 + CPU 冒烟非空；覆盖率未采集 ⚠️。

**边界**

- 逐层敏感度无真值，mock 标 ⚠️「待 M4/M5 采集」；不冒充实测。
- bits / recovery 是视图派生字段，真实 Run Record 无 `quality.recovery` / `scheme.bits`。
- 报告导出、AWQ、插件模板、PR 冒烟回归属 M4；7B / vLLM / GGUF 生产 / 多数据集离散度未开始。
- `echarts@5.5.1` 有 XSS 公告（GHSA-fgmj-fm8m-jvvx），已升级 `6.1.0`，`npm audit` 0 漏洞。

## v0.3.0 — 2026-11-24

M2 多方案统一评测。第三个代码里程碑。

**新增**

- `backends/llmcompressor.py`：`LlmCompressorW4A16` 泛化为 `algorithm=rtn/gptq` + `group_size=64/128`；adapter 名嵌入算法（`llmcompressor-w4a16-gptq` / `-g64`），RTN 名保持 M1 不变，config_hash 随之区分方法。
- `ci/m2_methods.py`：`--method baseline/rtn/gptq/compare` 四阶段编排，`--group-size` 可选；FP16/RTN/GPTQ 同一协议（`max_memory={0:5GiB,cpu:8GiB}`、wikitext2 64×512）；量化后 `os.execv` 新进程隔离评估；`--resume-state` 续跑；compare 输出方法 × 指标矩阵（`m2_matrix.json`）。
- `tests/test_m2_adapter.py`：GPTQ 名 / 算法 / group_size、非法参数拒绝、config_hash 区分、三方法 compare 恢复率方向（8 个测试）。

**实测（本机 RTX 5060 Laptop 8 GB，同一协议）**

- Qwen2.5-3B-Instruct，commit `aa8e7253…`；wikitext2 前 64×512 token。
- 恢复率：RTN **0.7250** → GPTQ g128 **0.9432** → GPTQ g64 **0.9575**；PPL 11.1320（FP16）/ 15.3553（RTN）/ 11.8024（GPTQ g128）/ 11.6266（GPTQ g64）。
- GPTQ g128 量化 349.3 s，g64 365.3 s；RTN 重跑 136.4 s，产物 sha256 与 M1 完全一致（可复现）。
- 权重：FP16 5.76 GiB；W4A16 g128 1.92 GiB，g64 1.96 GiB。

**边界**

- 结论限定：GPTQ 改善 RTN 是本机 3B + wikitext2 实测；不覆盖 7B / 多数据集 / 多 seed 离散度。
- 峰值显存仍是 HF 反量化后的 BF16 足迹，不代表 4-bit kernel 占用；TTFT / tok·s⁻¹ 噪声大，只作量级参考。
- vLLM、7B 正式评测、UI、GGUF 生产未开始；失败 / 中断 Run 保留在 `runs/m2-methods/crucible.db`。

## v0.2.0 — 2026-11-23

M1 单方案全链路。第二个代码里程碑。

**新增**

- `backends/`：llmcompressor W4A16（RTN，group 128）白盒 adapter；`prebuilt` 黑盒 FP16 基线 adapter。
- `methods/`：目录产物 `save_artifact_dir` / `reference_artifact_dir`，树摘要按相对路径 + 大小 + 文件 sha256 计算；`ArtifactRecord` 新增 `artifact_format` / `artifact_kind`（有默认值，旧记录可读）。
- `runners/`：`Pipeline.resume()` 支持跨进程续跑 validate / evaluate / compare；compare 支持 `baseline_run_id` 与逐指标恢复率。
- `eval/`：wikitext2 PPL（64×512 token）+ 贪心生成效率（TTFT / TPOT / tok·s⁻¹）；进程隔离评估。
- `registry/`：`CalibrationManifest`（dataset / revision / samples / seq_len / seed + digest）。
- `ci/`：`ci/m1_qwen_w4a16.py` 两阶段全链路；`requirements-m1.txt` 锁定 M1 依赖。
- `tests/`：49 个 unittest（GPU 测试默认 skip，开关实测通过），新增恢复率方向、目录产物寻址 / 篡改、基线路径、校准 manifest。
- 文档：数据源手册 / 开发日志 / 成本预算建正文；README / CONTRIBUTING / CODEBUDDY 更新。

**实测（本机 RTX 5060 Laptop 8 GB）**

- Qwen2.5-3B-Instruct，commit `aa8e7253…`；wikitext2 前 64×512 token。
- FP16 PPL 11.1320 → W4A16 PPL 15.3553；恢复率 **0.7250**；权重 6.18 GB → 2.06 GB。
- 量化耗时 205.1 s；峰值显存 6.80 GB（FP16）/ 6.54 GB（W4A16，含反量化）。

**边界**

- RTN 是无误差补偿的弱基线；恢复率 0.725 是负结果，不是 W4A16 的普遍结论，GPTQ 对照放 M2。
- 3× 而非 4×：`lm_head`/词嵌入（tied，约 0.62 GB）保留 BF16，Linear 约 4.125 bit/weight；4× 只在全部参数 4-bit 且无 scale 开销时成立。
- `compressed-tensors` HF 路径会反量化，6.54 GB 峰值显存是 BF16 足迹，不代表 4-bit kernel；效率对比与 FP16 基线不同配置，不能直接比较。
- vLLM、7B、UI、多方法均未开始；失败 / 中断 Run 全部保留在 `runs/m1-qwen3b/crucible.db`。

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
