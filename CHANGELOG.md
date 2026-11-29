# CHANGELOG

> **当前版本**：v0.11 · **对应 tag**：`v0.10.0` · **更新日期**：2026-11-29
> 本文档记录每个代码 tag 交付了什么；无 tag 的文档刷新不在此计条目。


## v0.10.0 — 2026-11-29

M10 面板交互与图表可读性。第十个代码 tag；M9 结项后按负责人授权重开，不改变 L4 schema 与派生契约。

**新增**

- `GET /charts` 支持 `stage` / `status` / `limit`，与 `/runs` 同参；`api/contract.py` 视图点补 `created_at`，不写回 Run Record。
- `web/` 接入筛选、按 run_id / 模型 / adapter 搜索、按创建时间或恢复率升降序；Pareto 权重改 GiB，bitwidth 按 bit 分组并去重，逐层图单 adapter 折线 / 多 adapter 5%–95% 分位热力；空态 / 单点 / mock 显式提示。
- 卡片栅格与 375px 单列响应式、深浅主题、当前视图 JSON 导出；`web/styles.css`；README 中英嵌入真实整页截图。
- `docs/记录/验收报告/assets/panel-m10.png`、`panel-m10-mobile.png`。

**实测**

- 154 unittest（系统 6 skip = 1 GPU + 4 HTTP + 1 numpy）+ 16 前端测试全绿；CPU 四阶段冒烟 4 条 Run。
- 无头 Chromium 基于 `runs/m8-cloud/crucible.db` 真实数据（16 Run / 5 adapter / 140 逐层点）渲染：1440px 与 375px 均无横向溢出，console 无报错，JSON 导出成功。
- 本阶段无新增量化指标；面板仍只读 `api/contract.py` JSON，mock 逐层数据继续显式标 ⚠️。

**边界**

- 不改 L4 `RunRecord` schema、不改 `MethodAdapter` 契约、不写回 `quality.recovery` / `scheme.bits`。
- Playwright / Chromium / Noto CJK 仅为一次性本地截图工具，未写入项目依赖；复现需自行安装。
- `main` 与 tag `v0.10.0` 已推送 GitHub `tochikoma777/crucible`；推送前需配置可用的 GitHub 凭据。

## v0.9.0 — 2026-11-29

M8 7B 云端白盒评测。第九个代码里程碑，也是首个付费云端阶段。

**新增**

- `scripts/m8_cloud.sh`：`upload` / `env` / `run` / `fetch` 子命令，支持 AutoDL 自定义端口、`M8_NO_GPU=1` 无卡模式准备、离线缓存运行与证据回传；凭据只读仓库外环境变量。
- 云端 7B 完整矩阵证据：`runs/m8-cloud/`（FP16 / RTN / GPTQ g128 / AWQ g128 / GPTQ g64，16 条 Run），3B 无 offload 对照：`runs/m8-3b-noload/`。
- 口径与经验落盘：`docs/记录/数据源手册.md` §13、`docs/记录/经验固化.md` E4、`docs/参考/经验库/` 跨项目规则。

**实测**

- 7B FP16 PPL 9.4815；RTN 0.9274、GPTQ g128 0.9548、AWQ g128 0.9580、GPTQ g64 0.9605；24 GiB 下无 OOM，M5 本机 8 GiB 的 RTN ⚠️ 确认为显存限制。
- 3B 无 offload 对照：FP16 11.1328、RTN 0.7250、GPTQ g128 0.9527；与 M2 offload 协议分列。
- 153 unittest（系统 5 skip / 云端 8 skip）+ 7 前端测试全绿；PR 门禁三步 PASS；实际扣费约 9 元（上限 10 元）。
- 逐层 FP16↔量化重建误差 ⚠️ 仍未采集；云端数据与凭据按确认清理。

## v0.8.0 — 2026-11-27

M7 逐层敏感度真值采集与面板消费。第八个代码里程碑。

**新增**

- `eval/harness.py`：evaluate 时 `output_hidden_states=True`，按同 64×512 窗口计算逐层相对隐藏态变化，写入 `metrics.diagnostic.layer_error`（36 层逐层可索引）；不改 L4 schema、不写回 `quality.recovery`。
- `api/contract.py` / `web/src/charts.js`：从真实 Run Record 派生 `layer_sensitivity.points`（含 `run_id` 可下钻），`mock=false`；无真值时才回退 mock 并标 ⚠️。
- 口径落盘 `docs/记录/数据源手册.md` §12；`tests/test_harness.py`（3 项）+ `tests/test_api.py`（2 项）+ 前端真值渲染测试（1 项）。

**实测**

- 复用 M6 seed=7 GPTQ g128 产物，`--resume-state` 新进程只重评：evaluate run `7e03c6c47c05876c74cb0743`，PPL 11.627836（与 M6 逐位一致），36 层 / 32768 token / 64 窗口，`error` 范围 0.264659–19.305201；L1（embedding→decoder 尺度跃迁）与 L36（0.875582）为异常层。
- 153 unittest（5 skip）+ 7 前端测试全绿；PR 门禁 4 行 PASS；CPU 四阶段冒烟 4 条 Run。

**边界**

- 指标是 baseline-free 敏感度代理，**不是** FP16 ↔ 量化重建误差；8 GiB 无法同时加载 3B FP16 与量化模型，对照真值 ⚠️ 未采集。
- 单次 Run 的诊断不写成普遍结论；7B 与 3B 不混算；CPU / GPU 效率口径分列。

## v0.7.0 — 2026-11-27

M6 稳健性与可复现。第七个代码里程碑。

**新增**

- 多 seed 离散度协议：固定 3B / GPTQ g128 / wikitext2 校准，只变 seed（7 / 13 / 42）；显式按 seed 打乱校准集使 seed 真正生效。
- 第二数据集对照：wikitext-103-v1（锁同 revision `b08601e04326c79dfdd32d625aee71d232d685c3`，64×512 窗口），同 3 seed；`ci/m2_methods.py` 新增 `--eval-dataset` / `--eval-dataset-config` / `--eval-dataset-revision` / `--eval-dataset-split`，`eval.worker` 同口径。
- 派生离散度视图：`api/report.py::build_dispersion` + `render_markdown` + `--dispersion-root`；不改 L4 schema、不写回 `quality.recovery`；6 项新测试（`tests/test_dispersion.py`）。

**实测**

- wikitext2 GPTQ PPL 11.6153–11.6278（极差 0.0125），恢复率 0.9574–0.9584（极差 0.0010）；wikitext103 PPL 11.6283–11.6752（极差 0.0468），恢复率 0.9557–0.9596（极差 0.0039）；FP16 基线 PPL 不随 seed 变。
- 139 既有 unittest + 6 离散度 + 3 seed 开关 = 148 unittest（5 skip）+ 6 前端测试全绿；PR 门禁三步 PASS。

**边界**

- `shuffle_calibration_samples=True` 在本机 llmcompressor 0.15 build 上触发 `RandomSampler` float 索引崩溃；保留失败 Run，改用显式打乱，协议差异见 `docs/记录/数据源手册.md` §11.4。
- 逐层敏感度真值仍未采集（mock ⚠️）；7B 白盒评测仍 ⚠️ 无结果；vLLM kernel / GGUF 量化生产仍不做。

## v0.6.0 — 2026-11-26

M5 正式评测与社区接入。第六个代码里程碑。

**新增**

- `backends/gguf_llamacpp.py`：GGUF 黑盒 `MethodAdapter`，容器头解析、adapter（`gguf_llamacpp` / `gguf_llamacpp_cpu`）、`llama-server` 客户端与后端 validator；GGUF 产物原地引用，不复制、不生产。
- `eval/llamacpp_engine.py` / `eval/gguf_worker.py` / `eval/gguf_eval.py`：x86-64 ABI 钉死的 ctypes 引擎读 logits 算 teacher-forced PPL，独立 worker；生成探针走 `/v1/completions`，客户端计时；记录 build / offload 层数 / 导入顺序等诊断。
- `ci/m5_gguf.py`：validate → evaluate → compare 全流程 CLI，导入 FP16 evaluate Run Record 作基线，协议字段不一致即拒绝；产出 `gguf_result.json`。
- `ci/community_results.py`（`crucible-community-result/1`）：社区结果最小字段校验、协议对照、派生恢复率；纯 stdlib，不写 L4 / RunStore。
- `ci/m2_methods.py` / `backends/llmcompressor.py`：非默认显存预算写入 recipe 并用 `device_map="auto"` 加载（7B 在 8 GiB 上 offload）；非默认预算的续跑评测走隔离 worker；默认 3B recipe 哈希不变。
- `README.en.md`：英文 README（安装 / 5 分钟上手 / 贡献方法 / 实测与边界）；中文 `README.md` 权威，不新增结论。
- 测试：139 个 unittest（新增 GGUF 31 + 社区 schema 19 + 预算 2），前端仍 6/6。

**实测**

- 7B FP16 基线（Qwen2.5-7B-Instruct `a09a3545…`，wikitext2 64×512，`max_memory={0:7GiB,cpu:9GiB}`）：PPL **9.4774**、权重 14.20 GiB、峰值显存 6.99 GiB、PPL 用时 11780 s、TTFT 133 s / 0.012 tok/s；证据在 `runs/m5-7b/crucible.db`。⚠️ 8 GiB 卡必须 offload，单次评测 3.3 h，不写成可用配置。
- 3B GGUF Q4_K_M（Qwen2.5-3B-Instruct-GGUF `7dabda4d…`，llama.cpp `b12359-b1b770d90`）：CPU PPL **11.7177** / 恢复率 **0.9500**，GPU PPL **11.6537** / 恢复率 **0.9552**（对 FP16 11.1320）；证据在 `runs/m5-gguf/{cpu-3b,gpu-3b}/`。
- 社区结果校验 CLI 与 fixture（取自真实 M2 GPTQ g128 评测）通过；PR 三步与前端 6/6 本地实跑通过。

**边界**

- GGUF 只做用户产物黑盒接入，不自实现量化生产（🔒 2026-11-25 负责人裁决）；PPL 直调引擎（OpenAI 兼容接口拿不到 prompt logprob，🔒 同日裁决），加载 / 生成走兼容接口；x86-64 ctypes ABI 钉版，换 llama.cpp 须重验。
- 7B 与 3B 不同模型，不混算恢复率；CPU / GPU 效率分列；GGUF 原生 kernel 的权重 / RSS 不同于 HF 反量化足迹。
- ⚠️ 7B 白盒 RTN：量化成功（504.831 s，5.56 GB 产物），但普通 / 隔离评测进程都在 `compressed_tensors` 全量反量化时 CUDA OOM，8 GiB 卡拿不到 PPL；失败 Run 保留在 `runs/m5-7b/crucible.db`，不外推恢复率。
- 多数据集 / 多 seed 离散度、vLLM kernel、逐层敏感度真值仍未获得；覆盖率未采集 ⚠️。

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
