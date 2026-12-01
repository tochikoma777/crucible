# CODEBUDDY.md

This file provides guidance to CodeBuddy Code when working with code in this repository.

> **文件名**：CODEBUDDY.md（固定，不带版本号）
> **当前版本**：v1.17 · **对应 tag**：`v0.10.0` · **当前阶段**：阶段十三结项后维护（挂起，不自动开工）· **生成日期**：2026-11-29
> **维护方**：Code Agent（全权负责本仓库代码与文档）
> **上游文档**：docs/设计方案.md · docs/执行手册.md · docs/文档维护日志.md · docs/决策台账.md
> **标注约定**：🔒 已定 · ⚠️ 待实测 · ❌ 已否决 · `—` 空态
> **本文档唯一回答的问题**：在这个仓库里干活要守什么

**地位**：本仓库内全部代码与文档均由 Code Agent 负责和维护，**不存在 SSOT 只读约束**。负责人只做关键决策与审核输出，不编写任务卡、不维护文档。给人看的安装与贡献规范见 CONTRIBUTING，本文不重复。

**开工入口 🔒**：每次 clear/init 后的新会话，负责人**只需输入 `/start`**（自定义命令，`.codebuddy/commands/start.md`），我会自动读 `docs/状态.md` → 本文件 → 当前任务卡并开工，**无需额外提示词**。若本文件被 `/init` 重新生成导致规约丢失，按 `docs/状态.md` 与 `docs/执行手册.md` 重建关键规约。**不得凭记忆假设任何状态**；文档与记忆冲突时以文档为准。

**首版局限**：M0 骨架 + M1（RTN）+ M2（FP16 / RTN / GPTQ 矩阵）+ M3 面板首版 + M4 扩展与 CI（AWQ、插件模板、PR 门禁、报告导出）+ M5（7B 正式评测、GGUF 黑盒接入、社区结果 schema）+ M6（多 seed / 第二数据集离散度、seed 生效、派生视图）+ M7（逐层敏感度真值采集与面板消费）+ M8（7B 云端白盒评测）已完成；M9 结项体检；M10 面板交互与真实截图已交付 `v0.10.0`。M2 结论：GPTQ 恢复率 0.943（g128）/ 0.958（g64），M1 的 0.725 是 RTN 方法下限。M4 实测：AWQ 恢复率 0.9219（W4A16_ASYM 两步配方，同协议），未改善 GPTQ；插件可一文件接入。**已裁决不做**：vLLM 专用 kernel、GGUF 产物自实现量化、逐层 FP16↔量化重建误差、覆盖率采集；逐层敏感度目前只有 baseline-free 代理真值（M7 已建，面板读真值、mock 仅回退标 ⚠️）。**不得编造命令或实测数据**。

**协作模式 🔒（负责人 2026-11-22 重新裁定）**：
- **负责人（人）**：唯一决策者；只做关键决策、审核输出。
- **Code Agent**：全权维护代码和文档、编写任务卡、执行开发、跑测试、提交打 tag、输出验收报告。
- 任务卡由 Code Agent 按 `docs/执行手册.md` §7 骨架自行编写，落盘 `docs/任务卡/`（首次写卡时建目录），阶段完成后归档到 `tmp/` 待删。
- 每个阶段完成后，负责人先执行 `/end` 收尾，再执行 clear + init 进入下一阶段；上下文按阶段隔离，本阶段交付必须全部落盘或在会话输出完毕。
- 无 Chat 助手、无总控 / 子阶段对话、无 sha256 人工核对、无「F 类只读」。

---

## 0. 常用命令（已实测）🔒

stdlib 单测与 CPU 冒烟零第三方依赖（Python ≥ 3.10）；M1 的真实量化命令必须用 `.venv/bin/python`（Python 3.13 实测）。全部从仓库根执行。

| 目的 | 命令 |
|---|---|
| 恢复状态并开工 | `/start`（`.codebuddy/commands/start.md`） |
| 阶段收尾 | `/end`（`.codebuddy/commands/end.md`） |
| 阶段切换 | `/end` → `/clear` → `/init` → `/start` |
| 创建 `.venv` + 装依赖 | `python3 -m venv .venv && .venv/bin/pip install -r requirements-m1.txt` |
| 跑全部测试 | `python3 -m unittest discover -s tests -t . -v` |
| 跑单个测试 | `python3 -m unittest tests.test_pipeline.PipelineTest.test_rerun_is_idempotent_for_the_artifact -v` |
| 跑单模块全部用例 | `python3 -m unittest tests.test_hashing -v`（`tests.test_<模块>` 形式，某模块回归时用） |
| GPU 测试（显式开关） | `CRUCIBLE_GPU_TESTS=1 .venv/bin/python -m unittest tests.test_m1_gpu -v` |
| PR CI 跑什么 | `.github/workflows/pr-smoke.yml`（PR → `main`，ubuntu-latest + Python 3.11）只跑三步：stdlib 单测、CPU 四阶段冒烟、恢复率门禁（仅数据完整性，无阈值）；不装 `.venv` 依赖，不跑 GPU 测试与前端 |
| M1 全链路 | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only`（另有 `--skip-baseline` 跳过基线、`--resume-state` 续跑） |
| M1 复用 FP16 基线（不重跑基线） | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --baseline-run-id <id> --quantize-only` |
| M2 三方法矩阵 | `ci/m2_methods.py`：`--method baseline` → `rtn` → `gptq` → `compare`，例如 `.venv/bin/python -m ci.m2_methods --method gptq --group-size 64 --workdir runs/m2-methods`（`--group-size 64/128` 可选；`--resume-state` 续跑；workdir 默认 `runs/m2-methods`；另有 `--model-id` / `--revision` / `--seed` / `--samples` / `--seq-len` / `--ppl-windows` 可调） |
| M5 GGUF 黑盒评测 | `.venv/bin/python -m ci.m5_gguf --gguf <x.gguf> --model-id <GGUF repo> --revision <commit> --tokenizer-path <FP16 snapshot> --tokenizer-model-id <id> --tokenizer-revision <commit> --lib-dir <llama.cpp 目录> --baseline-db runs/m2-methods/crucible.db --baseline-run-id <id> --base-model-id <FP16 id> --workdir runs/m5-gguf`（validate → evaluate → compare；`--device cpu|gpu`，默认 cpu；可选 `--server-bin` / `--threads` / `--seq-len` / `--max-windows` / `--max-new-tokens`；产出 `gguf_result.json`） |
| M5 7B FP16 基线 | `.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m5-7b --model-id Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --gpu-memory 7GiB --cpu-memory 9GiB --recipe-prefix qwen2.5-7b`（7B 协议 `{0:7GiB,cpu:9GiB}`，与 3B 的 `{0:5GiB,cpu:8GiB}` 不同，**不混算**；`--gpu-memory` / `--cpu-memory` / `--recipe-prefix` 由 `ci/m2_methods.py` 提供） |
| 社区结果校验 | `python3 -m ci.community_results <result.json>`（schema `crucible-community-result/1`；stdlib；`-` 读 stdin） |
| M6 多 seed 矩阵（3B GPTQ g128） | 每 seed 独立 workdir，依次 baseline → gptq → compare（seed 7 为例）：`.venv/bin/python -m ci.m2_methods --method baseline --seed 7 --shuffle-by-seed --workdir runs/m6/wikitext2-seed7` → 同命令改 `--method gptq` → 改 `--method compare`；seed 13 / 42 把 `--seed` 与 workdir 末位同步改为 `<N>`。seed 洗牌由 `--shuffle-by-seed` 显式开启（默认关闭以保持 M0–M5 重跑一致） |
| M6 第二数据集 | 在上述三条命令后追加 `--eval-dataset Salesforce/wikitext --eval-dataset-config wikitext-103-v1`（同锁 revision `b08601e04326c79dfdd32d625aee71d232d685c3`，窗口仍 64×512）；`eval.worker` 同口径 |
| 离散度报告 | `python3 -m api.report --db runs/m6/wikitext2-seed7/crucible.db --out runs/m6/dispersion-report.md --dispersion-root runs/m6`（派生视图，不改 L4 schema、不写回 `quality.recovery`） |
| M7 逐层敏感度真值 | 复用 M6 产物只重评：`.venv/bin/python -m ci.m2_methods --workdir runs/m6/wikitext2-seed7 --resume-state runs/m6/wikitext2-seed7/phase_quantize_gptq.json --seed 7 --shuffle-by-seed`（新进程 validate + evaluate，不重跑量化；写 `metrics.diagnostic.layer_error`，面板读真值、mock 仅回退） |
| M8 云端 7B 评测 | `scripts/m8_cloud.sh`：`upload`（推仓库，排除 `.venv` / `runs` / `node_modules`）/ `bootstrap`（upload + env）/ `env` / `run baseline|rtn|gptq|awq|compare` / `fetch`；凭据只从 `M8_HOST` / `M8_PORT` / `M8_USER` / `M8_KEY` 读（放仓库外 env 文件）；另有 `M8_VENV` / `M8_WORKDIR` / `M8_LOCAL_DIR` / `M8_CODE_DIR` / `M8_REMOTE_DIR` / `M8_MODEL_ID` / `M8_REVISION` / `M8_GPU_MEMORY` / `M8_CPU_MEMORY` / `M8_RECIPE_PREFIX` / `M8_PYTHON` / `M8_PIP_INDEX_URL` / `M8_TORCH_INDEX_URL` / `M8_INSTALL` 等可调（`scripts/m8_cloud.sh`；`M8_INSTALL=1` 才在已有 venv 上重装依赖），GPU 显存须 ≥20000 MiB；`M8_NO_GPU=1` 在无卡模式只装依赖不跑阶段；脚本不设 `HF_HUB_OFFLINE`，实测须由调用方前置 `HF_HUB_OFFLINE=1` 读离线缓存、不再下载模型 |
| M4 AWQ 实测 | `.venv/bin/python -m ci.m2_methods --method awq --workdir runs/m4-awq`（同 workdir 先 baseline → awq → compare；AWQ 量化本机约 35 min；compare 允许只有 baseline + 已跑的方法） |
| 插件模板冒烟 | `python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke`（一文件 = adapter + recipe + CLI；stdlib） |
| 恢复率门禁 | `python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json`（默认只验数据完整性；`--min-recovery <float>` 可选阈值，0.95 仅外部参考） |
| 报告导出 | `python3 -m api.report --db runs/m4-awq/crucible.db --out runs/m4-awq/report.md`（另支持 `--format json`；省略 `--format` 时按 `--out` 后缀推断格式，见 `api/report.py:315`；前端仍不读 SQLite 原始表） |
| CPU 四阶段冒烟 | `python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64`（另有 `--bits` / `--db` 可调） |
| 查冒烟记录条数 | `python3 -c "from core.store import RunStore; print(RunStore('runs/smoke/crucible.db').count())"` |
| 装面板依赖 | `.venv/bin/pip install -r requirements-web.txt`；`cd web && npm install`（Node ≥ 18） |
| 启动面板 API | `.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000`；端点 `GET /runs`、`GET /runs/{run_id}`、`GET /charts`；选库 `CRUCIBLE_DB=<db>` 或 `?db=<db>`，**默认库 `runs/m2-methods/crucible.db`**（裸启即读 M2 数据）；`/runs` 与 `/charts` 均支持 `stage` / `status` / `limit` 过滤 |
| 前端组件测试 | `cd web && npm test`（16 项；React SSR + 分组 / 下钻通路 / visualMap 回归 + 逐层真值渲染 / 回退 + 筛选 / 排序 / 搜索 / GiB / 空态） |
| 本地看面板 | `cd web && python3 -m http.server 8080` → `http://localhost:8080/index.html`（跨域时页面用 `window.CRUCIBLE_API` 指向 API） |

`-t .` 不可省略（`tests/` 按包导入；测试辅助在 `tests/support.py`，夹具在 `tests/fixtures/`，如 `recovery_matrix.json`）。M0/M1/M2 的 stdlib 单测直接 `python3`；涉及 torch / transformers 的命令必须用 `.venv/bin/python`（依赖锁 `requirements-m1.txt`：torch `2.11.0+cu128`、transformers `5.21.0`、llmcompressor `0.15.0`、compressed-tensors `0.20.1`、datasets `5.2.0`、accelerate `1.16.0`、lm_eval `0.4.13`，带 `--extra-index-url` 的 cu128 wheel 源；cu128 wheel 仅 sm_120 / RTX 5060 Laptop 实测，**换显卡需重装对应 wheel**）。面板依赖另锁在 `requirements-web.txt`（fastapi `0.165.0` / uvicorn `0.54.0` / httpx `0.28.1`），装进 `.venv` 后 3 个 HTTP 测试才不再 skip。`pyproject.toml` 仅供后续打包，安装流程未验证；当前无 build / lint 命令。M1 真实验证见 `runs/m1-qwen3b/`（gitignored）与 `docs/记录/数据源手册.md` §6；M2 见 `runs/m2-methods/` 与同手册 §8。`web/` 依赖锁在 `web/package.json`（react 18.3.1 / react-dom 18.3.1 / echarts 6.1.0）；`package-lock.json` 与 `node_modules/` gitignored。`npm test` 是前端唯一测试入口。联网下载模型 / 数据集的命令在本机（WSL2）需加 `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1`，否则 HF Hub 可能超时或 xet 报错；这是本机网络依赖，非通用必需。

## 1. 这个仓库是什么

Crucible，本地优先的 LLM 量化实验台。系统规格、契约、指标、模块结构看 `docs/设计方案.md`，本文不复述。

### 1.1 架构骨架（需读多个文件才能拼出的部分）

- **分层 → 目录**：L0 `env/` · L1 `registry/` · L2 `methods/` + `backends/` · L3 `runners/` · L4 `core/` · L5 `api/` + `web/` · L6 `ci/`。各层职责与「不负责」边界见 `设计方案.md` §2、§7。
- **唯一数据流**：`quantize → validate → evaluate → compare`。黑盒跳过 quantize，validate / evaluate / compare 不跳；阶段失败仍必须写 Run Record（`status=failed` / `interrupted`），不删。已实现的黑盒有两个：`prebuilt`（`backends/prebuilt.py::PrebuiltAdapter`，FP16 基线）与 `gguf_llamacpp`（`backends/gguf_llamacpp.py::GgufLlamaCppAdapter`，用户提供 GGUF 产物，M5）。
- **三个跨层契约**（英文名从第一行代码起固定）：`MethodAdapter`（白盒/黑盒收敛到同一个 `produce` 出口，幂等靠内容寻址）、`Recipe`（声明式，代码里是普通 `dict`；只有 `recipe_hash` / `config_hash` 进入 `Provenance`，recipe 正文不写回产物）、`RunRecord`（JSON schema 是前端唯一数据源，指标 `quality` / `efficiency` / `diagnostic` 分列不合并）。
- **贯穿全系统的验收口径**：任何对比结论都要能从图上的点下钻到那次 Run 的完整血缘（recipe → 环境 → 校准集 → seed → 指标 → 产物路径）；CPU 与 GPU 效率口径分列，不进同一张 Pareto 图。

**关键符号 → 文件**（跨层定位，省一次 grep）：
- `MethodAdapter` / `RunContext` / `ArtifactRef` → `methods/base.py:126` / `:21` / `:60`；`save_artifact` / `save_artifact_dir` → `methods/base.py:138` / `:174`
- `Pipeline` / `StageError` → `runners/pipeline.py:87` / `:45`
- `RunRecord` / `Metrics` / `Provenance` → `core/records.py:259` / `:229` / `:126`
- `config_hash` / `recipe_hash` / `sha256_tree` → `core/hashing.py:121` / `:116` / `:84`
- `RunStore` → `core/store.py:27`；`SchemaError` / `DuplicateRunError` → `core/errors.py`（schema 校验与 store 重复写入的实际抛出处）
- `MethodMeta` / `reference_artifact_dir` → `methods/base.py:40` / `:218`
- L5 派生（恢复率 / bits / 逐层点）→ `api/contract.py`；PPL 与逐层真值 → `eval/harness.py`；恢复率公式 → `eval/recovery.py`

### 1.2 M2–M10 实现边界

| 目录 | 状态 |
|---|---|
| `core/` `methods/` `runners/` `eval/` `backends/` `registry/` `ci/` `tests/` | M0–M2 已实现，可改可测 |
| `api/` `web/` | M3 已实现：`api/` FastAPI 输出 Run Record JSON 与图表视图；`web/` React + ECharts 四类图与下钻；可改可测 |
| `ci/plugin_template/` `ci/recovery_gate.py` `api/report.py` | M4 已实现：插件脚手架、PR 恢复率门禁、报告导出；CI workflow 在 `.github/workflows/pr-smoke.yml` |
| `backends/gguf_llamacpp.py` `eval/llamacpp_engine.py` `eval/gguf_worker.py` `eval/gguf_eval.py` `ci/m5_gguf.py` `ci/community_results.py` | M5 已实现：GGUF 黑盒接入（llama.cpp）与社区结果 schema；社区结果是外部对照层，不写回 RunStore |
| `backends/llmcompressor.py` `ci/m2_methods.py` `eval/worker.py` `eval/harness.py` `api/report.py` `tests/test_dispersion.py` | M6 已实现：按 seed 显式打乱校准集使 seed 真正生效；第二数据集 CLI 与 worker 同口径；`build_dispersion` 派生视图；不改 L4 schema 与 `MethodAdapter` 契约 |
| `eval/harness.py` `api/contract.py` `web/src/charts.js` `tests/test_harness.py` | M7 已实现：evaluate 采 `output_hidden_states` 逐层相对变化写入 `metrics.diagnostic.layer_error`；契约派生真值点、mock 仅回退；不改 L4 schema 与 `MethodAdapter` 契约 |
| `web/` + `web/tests/charts.test.js`（M10，已交付 `v0.10.0`） | 筛选 / 搜索 / 排序、Pareto GiB、bitwidth 分组、逐层单折线 / 多热力、响应式、深浅主题、当前视图 JSON 导出；保持零构建 UMD + ESM，不改 L4 schema 与 `api/contract.py` 派生语义；真实截图在 `docs/记录/验收报告/assets/` |
| `scripts/m8_cloud.sh` | M8 云端编排（upload / bootstrap / env / run / fetch）；凭据只读 `M8_*` 环境变量，不入库；不设 `HF_HUB_OFFLINE`，需调用方前置 |
| `env/` | 仅 `__init__.py` 一行 docstring、无实现，M3+ 接入；环境探测仍由 `ci/` 脚本内联 |
| `runs/` | 本地产物与 SQLite，gitignored；不得提交 |

`web/` 结构：`index.html` + `src/{charts,data,main}.js` + `styles.css` + `tests/charts.test.js`；无构建步骤，浏览器侧 UMD、测试侧 ESM。注意 `web/package.json:3` 与 `api/app.py:21` 仍写 `version="0.4.0"`（`pyproject.toml:6` 为 `0.1.0`），与仓库 tag `v0.10.0` 不一致：这是现状而非 tag 真值，别据此判断代码版本。

M2 真实验证：`ci/m2_methods.py` + `backends/llmcompressor.py`（`algorithm=rtn/gptq`、`group_size=64/128`）+ `eval/harness.py`；产出在 `runs/m2-methods/`。`backends/prebuilt.py` 是 FP16 基线的黑盒入口。三方法（FP16 / RTN / GPTQ）在统一协议（`max_memory={0:5GiB,cpu:8GiB}`）下评测，量化经 `os.execv` 新进程隔离。M3 面板只读 `api/contract.py` 的 JSON 契约：L4 Run Record 原样输出，恢复率 / bitwidth 是视图派生字段（不写回 schema），前端不读 SQLite 原始表。

M4 实现边界：`backends/llmcompressor.py` 的 `algorithm=awq` 在 llmcompressor 0.15 拆成 `transform.AWQModifier` + `QuantizationModifier(scheme="W4A16_ASYM")`（该版本没有单一可量化的 AWQModifier；Qwen2ForCausalLM 的 mappings 由注册表解析）；adapter 名 `llmcompressor-w4a16-awq` 与 RTN/GPTQ 的 config_hash 区分。协议与 M2 一致，scheme 有对称 / 非对称差异，对比时须写明。报告导出只读 `RunStore`，recipe 正文不写回产物，只导 `recipe_hash` / `config_hash` 与校准集文件路径（存在才读内容）。

M5 实现边界：GGUF 只做黑盒产物接入，不自实现量化生产（🔒 2026-11-25 负责人裁决）。`validate` 读 GGUF 容器头并真启一次 `llama-server`（OpenAI 兼容接口，加载校验）；`evaluate` 的 PPL 由 `eval/llamacpp_engine.py` 经 ctypes 直调 llama.cpp 动态库（OpenAI 兼容接口拿不到逐 token prompt logprob，同日裁决），分词与窗口和 `eval/harness.py` 同源（完整窗口同口径；`eval/gguf_worker.py:46-50` 会静默丢弃不足长的尾部窗口，HF harness 则会评分），跑在 `eval.gguf_worker` 子进程；生成效率探针走 `/v1/completions`（SSE，客户端计时）。`--device cpu` 的 backend id 是 `gguf_llamacpp_cpu`，与 GPU 的 `gguf_llamacpp` 分列。

GGUF 路径的三条硬约束：① ctypes ABI 按 x86-64 布局钉死（`_Params` 512 字节不透明缓冲，`n_gpu_layers` 偏移 16；`struct llama_batch` 56 字节），llama.cpp 换版本须重验（实测 build `b12359-b1b770d90`）；② `transformers` / `torch` 必须先于 llama.cpp 动态库导入（系统 `/usr/local/cuda` 的旧 cudart 会抢先加载并弄坏 torch），子进程用 `library_path_env` 把自带 cudart 排到 `LD_LIBRARY_PATH` 最前；③ `Pipeline` 的后端 validator 只在 `format_supported` / `readable` / `sha256_match` 全真时才调用，摘要不符的字节不交给后端加载。

进程隔离的隐藏入口是 `python3 -m eval.worker`（`eval/worker.py`；harness 实际用 `sys.executable -m eval.worker`）：`PerplexityEvaluator(isolated=True)` 通过 `subprocess.run` 调用它，stdout 输出 `@@METRICS@@` JSON 行；该 worker 支持 `--artifact-uri` / `--dataset` / `--dataset-config` / `--dataset-revision` / `--dataset-split` / `--seq-len` / `--max-windows` / `--max-new-tokens` / `--device` / `--max-memory`（四个 dataset 参数由 harness 传入，见 `eval/harness.py`），并硬编码 `format="compressed-tensors"`、`size_bytes=0`、`kind="directory"`（另有 `visibility="whitebox"`、`produced_by="isolated-evaluator"`）；产物目录名不是 64 位 hex 时 `eval/worker.py:42` 会伪造全零 sha256，不报错。M1 量化后的隔离由 `os.execv` 重启进程完成，与前者不是同一机制。GGUF 路径另有 `python -m eval.gguf_worker`（`eval/gguf_worker.py`，由 `eval/gguf_eval.py` 调用）作为第二套隔离入口，其参数集与 HF worker **不同**：`--gguf-uri` / `--tokenizer-path` / `--lib-dir` / `--build` / `--dataset` / `--config` / `--revision` / `--split` / `--seq-len` / `--max-windows` / `--n-gpu-layers` / `--threads`（`eval/gguf_worker.py:56-67`）。

**注意**：`设计方案.md` §7 的 `EnvironmentProbe` / `VramBudget` 与多个 `*Runner` 类仍是规划——`env/` 只有一行 docstring，`runners/` 只有单一 `Pipeline`，不要按设计文档的类名去找符号。

### 1.3 代码级不变量（改 schema / hash / store / 产物前必读）

- `model_revision` 规约上必须锁具体 commit；`core/records.py` 实际只拒绝 `main` / `master` / `latest` / `head` 四个名字（`FLOATING_REVISIONS` 黑名单），不做 commit 格式校验，例如 `local-seed-7` 可通过。
- `config_hash` = recipe（剔除 `dir` / 时间戳 / 产物路径等 volatile 字段）+ seed + model_id + model_revision + backend + adapter name/version（`core/hashing.py`）。
- `run_id` 含 `started_at`，重跑生成新 run_id；「重跑一致」指产物路径与 sha256 一致，不是 run_id 一致。
- `RunStore` 只追加、无 delete；相同 payload 重复保存是 no-op，同一 run_id 不同 payload 抛 `DuplicateRunError`。
- schema 封闭：Run Record 顶层与 `metrics` 未知 key 被拒绝；同一 run 内重复 artifact sha256 被拒绝。
- 产物：单文件 `<sha256>.<format>`；目录 `<sha256>`，树摘要按相对路径 + 文件大小 + 文件 sha256 计算（忽略 `.cache` / `.git`）。只接受 `file://`，格式白名单为 `json` / `safetensors` / `compressed-tensors` / `gguf`。
- `methods.save_artifact_dir()` 会**消费**传入的源目录（digest 新则 rename 到 `artifacts/<sha256>`，已存在则直接删除）；量化临时输出写在 `artifacts/.quantize-*`，调用方必须把它当一次性目录。
- 黑盒适配器的 `produce()` 不得执行；`Pipeline.quantize()` 对黑盒抛 `StageError`，`run_all()` 必须传 `prebuilt`。
- L5 数据契约：`api/contract.py` 原样输出 L4 schema；恢复率用 `eval/recovery.py` 从真实 PPL 派生，bits 从 `adapter_name` 派生（`prebuilt-fp16`=16、`wNaM`=N）；真实记录没有 `quality.recovery` / `scheme.bits` 字段。前端只消费该 JSON，不得直接读 SQLite。恢复率的基线取**第一条** `prebuilt-fp16` evaluate 记录（`api/contract.py:52-55`）；库里没有基线时所有点 `recovery=None`（不是报错），恢复率可 >1.0（`eval/recovery.py:36-39`），别当成 bug。
- 量化评估不能在量化进程内直接做：量化的 CUDA 状态会让后续加载失败。M1 用 `--quantize-only` → `os.execv` 新进程 → `Pipeline.resume()`；`PerplexityEvaluator(isolated=True)` 也可用子进程评估。

---

## 2. 权威顺序与冲突

- 对 Code Agent：`任务卡 > CODEBUDDY > 执行手册 > 设计方案 > 决策台账 > 其他文档`，只用于范围、粒度与验收标准。
- **负责人当场决策 > 文档既有结论**；冲突时以负责人决策为准，并同步更新相关文档。
- 文档之间互斥、任务卡与代码现状冲突：**停下** → 输出冲突报告（引双方原文 + 你的倾向） → **等负责人裁决**；不得自行取舍，不得用低优先级覆盖高优先级。**高优先级不等于正确**。
- 补漏不算冲突：高优先级文档没说、低优先级文档有规定 → 按低优先级执行，并在验收报告注明引用来源。

---

## 3. 红线（条文以 `docs/执行手册.md` §4 为准）

本文只列主题，不复制条文。

- 协作：交付必给文件；删除先列清单等确认；一次只做一件事；**Agent 有异议可直接提**。
- 数据与证据：实测优先，估算不冒充实测；真实运行证据非空；断言不打在注释 / 说明文字；时间驱动逻辑不只测当天；失败与中断的 Run 保留、`model_revision` 锁 commit、CPU / GPU 效率口径分列。
- 提交与命名（来源 `CONTRIBUTING.md` §提交规范；`执行手册.md` §4 与本文原未复述，而 `/start` 不读 CONTRIBUTING）：一个 commit 一类改动（骨架 / 功能 / 测试 / 文档分开）；不用 `git add -A`，按路径显式加入；禁止 `git clean -fd`（同 `执行手册.md` §4.1）；代码、配置项、CLI 输出、Run Record 字段名用英文，说明文档用中文，`README.md` 权威、`README.en.md` 不产生新结论。
- 每阶段完成即停下，等负责人 `/end` 收尾与 clear/init；不自行开始下一阶段。

---

## 4. 模块地图与「改哪跑什么」

模块结构以 `docs/设计方案.md` §7 为准。命令见 §0；下表只给测试范围。

| 改动模块 | 必须覆盖的测试范围 |
|---|---|
| `core/` · Run Record · RunStore | schema 校验、`config_hash` 稳定性、失败 / 中断运行保留、重跑一致性 |
| `methods/` · `backends/` | `MethodAdapter` 契约、三档接入（黑盒不执行算法）、目录产物寻址、recipe 编译 |
| `runners/` | 四阶段编排、`resume` 续跑；黑盒跳过 quantize；阶段失败仍写 Run Record |
| `eval/` | PPL / 生成效率口径、按 `execution.backend` 分列、恢复率、进程隔离 |
| `registry/` · `env/` | `CalibrationManifest` 与哈希、内容寻址缓存；硬件探测与 VRAM 预算（M1 记录在数据源手册） |
| `api/` · `web/` | Run Record JSON 契约、四类图用 mock 数据可渲染、点图下钻 |
| `ci/` | 插件模板冒烟、恢复率门禁、小基准回归 |
| 文档 / 配置 | 引用完整性；重命名后旧名 grep 为 0 |

---

## 5. 每阶段收尾（/end）

负责人输入 `/end` 后，严格按 `.codebuddy/commands/end.md` 执行；不再临时拼收尾步骤。

```
复跑测试 + 冒烟 → 校验 DoD / tag / git 干净
→ 刷新文档（CODEBUDDY / README / CHANGELOG / 文档维护日志 / 状态；
   开发日志 / 数据源手册 / 成本预算只有真实数据才建正文）
→ 写下一阶段任务卡（必写；已预写则校验不重写）
→ 将已完成 / 失效卡 `git mv` 归档到 `tmp/`（删除仍需确认）
→ 生成并归档验收报告八段 + 输出收尾清单 → 停下
```

- `tag` 只由代码里程碑触发；纯文档阶段 tag 不变。文档刷新提交不产生新 tag。
- 收尾自检：真实运行证据非空且不是单测冒充；`⚠️` / `❌` 没被写成 `✅`；「没做到」与「做到了」分开写；**未开始下一阶段**。
- 验收报告八段按 `docs/执行手册.md` §6 口径，**在会话输出并归档到 `docs/记录/验收报告/`**；会话与文件同文；缺段视为未完成。归档是过程快照，真值仍以 Run Record / 数据源手册为准。

---

## 6. 文档体系

| 位置 | 内容 | 维护 |
|---|---|---|
| 根目录 | `CODEBUDDY.md`（本文件）· `README.md` · `README.en.md`（英文，不产生新结论）· `CONTRIBUTING.md` · `CHANGELOG.md` · `LICENSE` | Code Agent |
| `docs/` 必读 | `状态.md`（开工第一必读）· `设计方案.md` · `执行手册.md` · `文档维护日志.md` · `决策台账.md` · `任务卡/` | Code Agent |
| `docs/` 参考 | `参考/原始需求.md` · `参考/协作规程.md` · `参考/输出规范.md` · `参考/经验库/全量.md` · `参考/经验库/执行版.md`（后两份按章节查，禁止全读） | Code Agent |
| `docs/` 占位 | `记录/数据源手册.md` · `记录/开发日志.md` · `记录/成本预算.md` · `记录/经验固化.md` · `记录/功能总览.md` | Code Agent |
| `tmp/` | 待删文档暂存；删除前必须列清单等负责人确认 | Code Agent |

---

## 7. 空态登记 ⚠️

| 项 | 值 |
|---|---|
| 代码 tag | `v0.10.0`（M10，2026-11-29，代码提交 `2813139`）；`v0.9.0`（M8，2026-11-29，代码提交 `d945200`）；`v0.8.0`（M7，2026-11-27，代码提交 `1d2b06b`）；`v0.7.0`（M6，2026-11-27，代码提交 `715089d`）；`v0.6.0`（M5，2026-11-25）；`v0.5.0`（M4，2026-11-25）；`v0.4.0`（M3）；`v0.3.0`（M2）；`v0.2.0`（M1）；`v0.1.0`（M0） |
| 当前阶段 | 阶段十二 M10 已交付 `v0.10.0`；阶段十三结项后维护卡挂起，`/start` 读到后停下等指派，不自动开工 |
| 测试状态 | 154 个 unittest（其中 `tests/test_harness.py` 3、`tests/test_api.py` 6、`tests/test_api_http.py` 4；系统 python 6 skip = 1 GPU + 4 HTTP + 1 numpy；GPU 开关实测 1 通过）；前端 `npm test` 16/16；PR 门禁三步 PASS；覆盖率未采集 ⚠️。注意：`tests/test_api.py:18` 在 `runs/m2-methods/crucible.db` 不存在时整类 6 项 skip（`runs/` gitignored，新 clone 会多 6 skip），此处 6/154 是本机 DB 在场的口径；「云端 8 skip」是 M8 旧口径，已不适用 |
| Agent 验收报告原文 | M1–M10 八段报告 + `结项总览.md` 已归档到 `docs/记录/验收报告/`；M0 未归档 ⚠️；M10 报告随 `v0.10.0` 收尾归档 |
| 本项目实测数据 | 真值统一在 `docs/记录/数据源手册.md` §8–§13（M2 / M4 AWQ / M5 / M6 离散度 / M7 逐层 / M8 云端 7B），本文不复述数字以免漂移。只记状态：M2 GPTQ 显著优于 RTN（M1 的 RTN 恢复率是方法下限）；M4 AWQ 未改善 GPTQ；M5 7B FP16 可跑但 ⚠️ 非可用配置、7B RTN ⚠️ 评测 OOM 无 PPL、3B GGUF 恢复率约 0.95；M6 组内极差小、FP16 基线不随 seed 变；M7 逐层真值已采；M8 24 GiB 云 GPU 上 7B FP16 / RTN / GPTQ / AWQ / GPTQ-g64 均成功、3B 无 offload 对照已补，M5 的 7B RTN ⚠️ 确认为本机 8 GiB 限制；M10 无新增量化指标，面板截图基于 m8-cloud 真实库（16 Run / 5 adapter / 140 逐层点）；逐层 FP16↔量化重建误差已裁决不做（⚠️ 未采集） |
