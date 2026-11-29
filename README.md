# Crucible

**本地优先的 LLM 量化实验台。** 它回答三个问题：一个量化方案比基线好吗、为什么、别人能不能原样重跑。

> 项目已结项 · 文档版本 v1.0.0 · 对应代码 tag `v0.9.0`（M8 是最终代码里程碑）· Apache-2.0
> [English](README.en.md) · 英文版仅翻译本文结论，以本文为准。

[为什么是 Crucible](#为什么是-crucible) · [五分钟上手](#五分钟上手) · [安装](#安装) · [核心概念](#核心概念) · [实测证据](#实测证据) · [可视化面板](#可视化面板) · [扩展方法](#扩展方法) · [命令速查](#命令速查) · [边界](#边界) · [文档](#文档)

---

## 为什么是 Crucible

生态里不缺量化零件：llmcompressor 能跑量化，lm-evaluation-harness 能打分。缺的是把「量化 → 验证 → 评测 → 对比」串成一条**可审计、可重跑、可横向比较**的流水线，再配一个记得住全部细节的实验记录本。

Crucible 补的就是这一层。

- **一次实验，全程留痕。** 每次 Run 都记下 recipe、环境、校准集、seed、指标和产物路径。失败和中断也保留，不抹掉。
- **同一把尺子量所有方法。** FP16、RTN、GPTQ、AWQ、GGUF 走同一套协议；CPU 和 GPU 的效率分列，不混进一张图。
- **扩展靠契约，不靠改内核。** 一个新方法 = 一个 Python 文件 + 一份 recipe + 一组冒烟测试。白盒交代码，黑盒只交产物。
- **图能回答问题，也能回到证据。** 四类图从真实 Run Record 派生，点一下就下钻到那次运行的完整血缘。
- **本地跑，离线也行。** 一台 8 GB 显卡可以跑完 3B 全链路；云端 7B 的准备阶段在无卡模式完成，只有评测才开 GPU。

## 五分钟上手

Python ≥ 3.10、纯 CPU、零第三方依赖。在仓库根目录执行：

```bash
python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64
```

命令打印四份 Run Record JSON 和一份 compare 视图，并写出：

- `runs/smoke/artifacts/<sha256>.json` — 内容寻址的产物；
- `runs/smoke/crucible.db` — SQLite RunStore。

这是一次**接线冒烟**：权重来自固定 seed 的随机数，做 4-bit 取整，只验证四阶段能跑通、记录能落库。它不代表任何量化方案的效果。

## 安装

所有模块从仓库根以 `python3 -m ...` 运行，不需要 `pip install` 本项目。`pyproject.toml` 为后续打包预留，安装流程未验证。

| 场景 | 依赖 | 命令 |
|---|---|---|
| stdlib 单测、CPU 冒烟 | 无 | 直接用系统 `python3` |
| 真实量化（3B / 7B） | `requirements-m1.txt` | `python3 -m venv .venv && .venv/bin/pip install -r requirements-m1.txt` |
| 面板服务端 | `requirements-web.txt` | `.venv/bin/pip install -r requirements-web.txt` |
| 前端测试 | Node ≥ 18 | `cd web && npm install` |

GPU 依赖锁在 `requirements-m1.txt`（torch 2.11.0+cu128、transformers 5.21.0、llmcompressor 0.15.0、compressed-tensors 0.20.1、datasets 5.2.0、accelerate 1.16.0、lm_eval 0.4.13）。cu128 wheel 只在 sm_120 / RTX 5060 Laptop 上实测过，换显卡要重装对应 wheel。涉及 torch / transformers 的命令必须用 `.venv/bin/python`。

在本机（WSL2）联网下载模型或数据集时，命令前加 `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1`，否则 HF Hub 可能超时或报 xet 错误。这是本机网络条件，不是通用要求。

## 核心概念

### 四阶段流水线

```
quantize → validate → evaluate → compare
```

- 黑盒方法（`prebuilt` / `gguf_llamacpp`）跳过 quantize，直接引用已有产物；validate / evaluate / compare 不跳。
- 阶段失败写 `status=failed`，中断写 `status=interrupted`，记录都不删除。
- 同一 recipe + 同一环境的重复调用返回同一 `ArtifactRef`；产物路径与文件名由 sha256 决定，重跑一致指产物一致，不是 run_id 一致。

### 三份契约

标识符、字段名从第一行代码起固定为英文。

- **`MethodAdapter`**（`methods/base.py`）：白盒和黑盒收敛到同一个 `produce` 出口，评测层不区分算法来源。产物的幂等靠内容寻址保证。
- **`Recipe`**：声明式配方，代码里是普通 `dict`。进入 `Provenance` 的只有 `recipe_hash` / `config_hash`，recipe 正文不写回产物。
- **`RunRecord`**（`core/records.py`）：前端唯一数据源。`quality` / `efficiency` / `diagnostic` 三组指标分列，不合并；schema 封闭，未知字段被拒。

### 目录地图

| 目录 | 职责 |
|---|---|
| `core/` | Run Record schema、canonical hash、SQLite RunStore |
| `methods/` | `MethodAdapter` 契约、`RunContext` / `MethodMeta` / `ArtifactRef` |
| `backends/` | llmcompressor W4A16（RTN / GPTQ / AWQ）与 prebuilt、GGUF 黑盒适配 |
| `runners/` | 四阶段编排；支持目录产物与基线恢复率 |
| `eval/` | PPL（wikitext2 / wikitext103）+ 生成效率探针；进程隔离评估；llama.cpp 引擎（ctypes） |
| `registry/` | 模型、校准集、产物缓存（M1 已有 CalibrationManifest） |
| `env/` | 硬件探测与 VRAM 预算（占位，探测由 `ci/` 内联） |
| `api/` `web/` | FastAPI 输出 Run Record JSON 与图表视图；React + ECharts 四类图与下钻 |
| `ci/` | tiny 冒烟、M1 单方法、M2 多方法矩阵、M5 GGUF 接入、社区结果校验 |
| `tests/` | stdlib unittest 测试 |

L0–L6 分层与「不负责」边界见 `docs/设计方案.md` §2、§7。

## 实测证据

下面的数字都来自真实 Run，存在 `runs/*/crucible.db` 里，完整口径和 run_id 见 `docs/记录/数据源手册.md`。读表时注意三点：PPL 越低越好，恢复率越高越好；**7B 与 3B 是不同模型，恢复率不互相计算**；峰值显存是 HF compressed-tensors **反量化后**的 BF16 足迹，不代表 4-bit kernel 的占用。

### 3B：方法与协议

环境：RTX 5060 Laptop 8 GB（sm_120）、WSL2、Python 3.13。固定 Qwen2.5-3B-Instruct commit `aa8e7253…`，wikitext2 前 64×512 token，FP16 基线走黑盒 `prebuilt`。

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-m1.txt
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  .venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only
```

| 指标 | FP16 | W4A16 RTN |
|---|---|---|
| PPL | 11.1320 | 15.3553 |
| 恢复率 | 1.000 | **0.7250** |
| 权重体积 | 5.76 GiB | 1.92 GiB |
| 峰值显存 | 6.34 GiB | 6.09 GiB（含反量化） |

RTN 是没有误差补偿的弱基线，0.725 是负结果，不是 W4A16 的普遍结论。产物只有约 3× 而不是 4×，是因为 `lm_head` / 词嵌入（tied，约 0.62 GB）保留 BF16，Linear 实际约 4.125 bit/weight。效率数字受 CPU offload 影响，与 FP16 不同配置，只作量级参考。失败与中断的 Run 都在 `runs/m1-qwen3b/crucible.db`。

同一模型、同一协议（`max_memory={0:5GiB,cpu:8GiB}`、wikitext2 64×512），FP16 / RTN / GPTQ 组成矩阵，回答 0.725 是方法下限还是协议问题：

```bash
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method rtn      --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method gptq     --workdir runs/m2-methods   # 或 --group-size 64
.venv/bin/python -m ci.m2_methods --method compare  --workdir runs/m2-methods
```

| 方法 | PPL | 恢复率 | 权重 | 量化耗时 |
|---|---|---|---|---|
| FP16 基线 | 11.1320 | 1.0 | 5.76 GiB | — |
| W4A16 RTN（g128） | 15.3553 | 0.7250 | 1.92 GiB | 136 s |
| W4A16 GPTQ（g128） | 11.8024 | **0.9432** | 1.92 GiB | 349 s |
| W4A16 GPTQ（g64） | 11.6266 | **0.9575** | 1.96 GiB | 365 s |

GPTQ 把恢复率从 0.725 提到 0.943（g128）/ 0.958（g64）——**M1 的 0.725 是 RTN 方法下限，不是 W4A16 或协议的问题**。TTFT / tok·s⁻¹ 噪声大，只作量级参考。

第三个白盒方法 AWQ 在 M2 同协议下实测。llmcompressor 0.15 的 AWQ 是 `transform.AWQModifier` + `QuantizationModifier(scheme="W4A16_ASYM")` 两步配方，与 RTN / GPTQ 的 symmetric W4A16 有 scheme 差异，对比时要写明。

```bash
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m4-awq
.venv/bin/python -m ci.m2_methods --method awq      --workdir runs/m4-awq
.venv/bin/python -m ci.m2_methods --method compare  --workdir runs/m4-awq
python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke
python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json
python3 -m api.report --db runs/m4-awq/crucible.db --out runs/m4-awq/report.md
```

| 方法 | PPL | 恢复率 | 权重体积 | 量化耗时 |
|---|---|---|---|---|
| FP16 基线 | 11.1320 | 1.0 | 5.76 GiB | — |
| W4A16 AWQ（g128，ASYM） | 12.0755 | **0.9219** | 1.93 GiB | 2091.7 s |

AWQ 高于 RTN 的 0.725，但没有改善 GPTQ 的 0.943（g128）/ 0.958（g64）。本机 8 GiB 量化约 35 min。报告导出含方法 × 指标矩阵与 Run 血缘（recipe / config hash、环境 digest、校准集、seed、指标、产物路径），前端不读 SQLite 原始表。

### 7B：从 8 GB 到 24 GB

Qwen2.5-7B-Instruct，锁 commit `a09a35458c702b33eeacc393d103063234e8bc28`，沿用统一协议（wikitext2 test 64×512、HF tokenizer、进程隔离）。8 GiB 卡配 `max_memory={0:7GiB,cpu:9GiB}` 分块 offload，与 3B 的 `{0:5GiB,cpu:8GiB}` 不同，只在 7B 内部比较。

```bash
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m5-7b \
  --model-id Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --gpu-memory 7GiB --cpu-memory 9GiB --recipe-prefix qwen2.5-7b
```

| 方法 | PPL（64×512 = 32768 token） | 权重 | 峰值显存 | 加载 | PPL 用时 | 生成 |
|---|---|---|---|---|---|---|
| FP16 基线 | **9.4774** | 14.20 GiB | 6.99 GiB | 85.3 s | 11780 s（3.27 h） | 0.012 tok/s，TTFT 133 s |

8 GiB 卡上 7B FP16 必须 CPU offload，单次评测 3.3 小时，生成探针几乎不可用（tpot 77 s/token）——这是实测值，不是可用配置。白盒 RTN（g128）在同协议下量化成功（504.8 s，产物 5.56 GB），但普通进程和隔离 worker 两次评测都在 `compressed-tensors` 全量反量化时 CUDA OOM。所以 **7B 没有可用的白盒 PPL / 恢复率，标 ⚠️**：缺的是评测结果，不是量化产物；失败 Run 保留在 `runs/m5-7b/crucible.db`。

同一锁 commit 的模型换到 AutoDL RTX 4090 24 GiB，同协议、seed 7、`--gpu-memory 22GiB --cpu-memory 4GiB`，不再 CPU offload。证据在 `runs/m8-cloud/`，3B 无 offload 对照在 `runs/m8-3b-noload/`。

| 方法 | PPL | 恢复率 | 权重 | 量化耗时 |
|---|---|---|---|---|
| FP16 基线 | 9.4815 | 1.0000 | 14.20 GiB | — |
| W4A16 RTN g128 | 10.2242 | 0.9274 | 5.18 GiB | 55.1 s |
| W4A16 GPTQ g128 | 9.9303 | 0.9548 | 5.18 GiB | 126.1 s |
| W4A16 AWQ g128 (ASYM) | 9.8973 | 0.9580 | 5.20 GiB | 270.3 s |
| W4A16 GPTQ g64 | 9.8714 | **0.9605** | 5.27 GiB | 126.4 s |

M5 的 7B RTN ⚠️ OOM 是本机 8 GiB 限制；24 GiB 下 RTN / GPTQ / AWQ 都能跑。峰值显存 14.6–14.9 GiB 仍是 HF 反量化足迹，不是 4-bit kernel。无卡模式完成模型、依赖、sha256 校验，GPU 模式只跑实测，实际扣费约 9 元。口径与 run_id 见 `docs/记录/数据源手册.md` §13。

### GGUF：CPU 路线

用户提供 `qwen2.5-3b-instruct-q4_k_m.gguf`（Qwen/Qwen2.5-3B-Instruct-GGUF，锁 commit `7dabda4d13d513e3e842b20f0d435c732f172cbe`，sha256 `626b4a6678b8…`），分词器用 FP16 快照 `aa8e7253…`；llama.cpp build `b12359-b1b770d90`。边界：**只做黑盒产物接入，不自实现 GGUF 量化生产**。PPL 走引擎动态库（ctypes），加载校验与生成探针走 OpenAI 兼容接口。

```bash
.venv/bin/python -m ci.m5_gguf --gguf runs/m5-gguf/gguf/qwen2.5-3b-instruct-q4_k_m.gguf \
  --model-id Qwen/Qwen2.5-3B-Instruct-GGUF --revision 7dabda4d13d513e3e842b20f0d435c732f172cbe \
  --tokenizer-path <FP16 snapshot> --tokenizer-model-id Qwen/Qwen2.5-3B-Instruct \
  --tokenizer-revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --lib-dir runs/tools/llama-b12359/llama-b12359 \
  --baseline-db runs/m2-methods/crucible.db --baseline-run-id af278a399f003a9d90cfef24 \
  --base-model-id Qwen/Qwen2.5-3B-Instruct --device cpu|gpu --workdir runs/m5-gguf/<device>-3b
```

| 运行 | backend | PPL | 恢复率（对 FP16 11.1320） | 权重 | 加载 | PPL 用时 | 峰值 RSS | 生成 |
|---|---|---|---|---|---|---|---|---|
| CPU（4 线程） | `gguf_llamacpp_cpu` | 11.7177 | **0.9500** | 1.96 GiB | 2.58 s | 298.1 s | 4.84 GiB | 5.08 tok/s，TTFT 1.96 s |
| GPU（全层 offload） | `gguf_llamacpp` | 11.6537 | **0.9552** | 1.96 GiB | 0.70 s | 23.16 s | 2.85 GiB | 76.63 tok/s，TTFT 0.039 s |

GGUF Q4_K_M 走 llama.cpp 原生 kernel，权重与峰值内存的含义不同于 HF 反量化足迹；CPU 和 GPU 效率分列，不进同一张 Pareto 图。PPL 与 FP16 基线用同一份 HF tokenizer 和同一窗口切法，恢复率可比。ctypes ABI 按 x86-64 build `b12359-b1b770d90` 钉死，换 llama.cpp 版本须重验。

### 多 seed 与第二数据集

3B / W4A16 GPTQ g128 固定模型、recipe 与协议，只变 seed（7 / 13 / 42）和评测集（wikitext2 / wikitext103，同锁 revision、64×512），给出离散度而不是单次结论。seed 真正生效靠量化前按 seed 显式打乱校准集；`shuffle_calibration_samples` 保持 `False`（直接开 `True` 会触发 llmcompressor 0.15 的 `RandomSampler` float 索引崩溃，失败 Run 已保留）。

| 评测集 | seed | FP16 基线 PPL | GPTQ PPL | 恢复率 | 量化耗时 |
|---|---|---|---|---|---|
| wikitext2 | 7 / 13 / 42 | 11.1320 | 11.6278 / 11.6200 / 11.6153 | 0.9574 / 0.9580 / 0.9584 | 323.6 / 352.2 / 382.7 s |
| wikitext103 | 7 / 13 / 42 | 11.1584 | 11.6752 / 11.6541 / 11.6283 | 0.9557 / 0.9575 / 0.9596 | 340.6 / 338.6 / 342.6 s |

派生报告 `python3 -m api.report --dispersion-root runs/m6 ...`（不改 L4 schema、不写回 `quality.recovery`）给出组内极差：wikitext2 PPL **0.0125** / 恢复率 **0.0010**；wikitext103 PPL **0.0468** / 恢复率 **0.0039**。FP16 基线 PPL 对 seed 完全不敏感，离散度来自量化阶段。跨数据集绝对 PPL 不可直接比；M2 单次 0.9432 因协议变更不与 M6 数值直接比。详见 `docs/记录/数据源手册.md` §11。

### 逐层诊断

3B GPTQ g128 复用 M6 seed=7 产物，只在新进程重评（不重跑量化）；evaluate run `7e03c6c47c05876c74cb0743` 写入 `metrics.diagnostic.layer_error`，36 层逐层可索引。

| 项 | 值 |
|---|---|
| PPL | 11.627836（与 M6 seed=7 逐位一致） |
| 指标 | `relative_hidden_state_change`，同 64×512 窗口，baseline-free 代理 |
| error 范围 | 0.264659 – 19.305201 |
| 异常层 | L1 19.305201（embedding → decoder 尺度跃迁）、L36 0.875582 |

面板热力图读真值、可点图下钻到该 run；没有真值才回退 mock 并标 ⚠️。口径与证据见 `docs/记录/数据源手册.md` §12。FP16 对照逐层重建误差未采集 ⚠️（8 GiB 无法同时加载 3B FP16 与量化模型）。

## 可视化面板

面板以 `RunStore` 为源：`api/` 输出 L4 Run Record JSON 和图表视图，`web/` 用 React + ECharts 渲染四类图，点图下钻。前端不直接读 SQLite。

```bash
.venv/bin/pip install -r requirements-web.txt
cd web && npm install
# 终端 A：API
.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
# 终端 B：页面（Node ≥ 18 仅测试需要）
python3 -m http.server 8080
```

- 端点：`GET /runs`、`GET /runs/{run_id}`、`GET /charts`；选库用 `CRUCIBLE_DB=<db>` 或 `?db=<db>`（默认 `runs/m2-methods/crucible.db`）。
- 四类图：Pareto（`recovery` × `weight_bytes`，按 `execution.backend` 分组）、bitwidth（`bits` × `recovery`）、逐层敏感度热力（M7 起读真值，无真值时回退 mock 并标 ⚠️）、Run 血缘（点图下钻到单次 Run 全链路）。
- 契约：`recovery` 由 `eval/recovery.py` 从真实 PPL 派生，`bits` 从 `adapter_name` 派生；两者都不是 Run Record 存储字段，`api/` 不写回 schema。

实测：API 读 M2 库 `/runs` 200（11 条）、`/charts` 200（4 点），恢复率 `[1.0, 0.7250, 0.9432, 0.9575]`；真实数据渲染 SVG 通过；`cd web && npm test` 7/7。

## 扩展方法

一个贡献 = 一个实现 `MethodAdapter` 的 Python 文件 + 一份 recipe + 一组冒烟测试。白盒实现 `produce` 做量化；黑盒直接返回已有产物的 `ArtifactRef`。评测层不区分来源，产物走内容寻址。

最快路径是复制 `ci/plugin_template/example_adapter.py`，改名 adapter、RECIPE 和 KIND，再配一个 `tests/test_plugin_template.py` 那样的冒烟测试。模板权重是合成的，只证明第三方方法能走完四阶段、不改 L4 schema 与 adapter 契约，不代表任何效果。

外部结果用 `crucible-community-result/1` 交换：方法 / 锁 commit 的模型 / 协议（数据集、配置、锁 commit 的 revision、split、窗口）/ 指标 / 产物摘要。未知字段拒绝，恢复率由 `baseline_ppl` 和 PPL 派生、不接受提交值。校验器是纯 stdlib，**不写回 L4 Run Record，也不进 RunStore**。

```bash
python3 -m ci.community_results tests/fixtures/community_result.json
```

## 命令速查

| 目的 | 命令 |
|---|---|
| 跑冒烟 | `python3 -m ci.tiny_model --workdir runs/smoke` |
| 跑全部测试 | `python3 -m unittest discover -s tests -t . -v` |
| 跑单个测试 | `python3 -m unittest tests.test_pipeline.PipelineTest.test_rerun_is_idempotent_for_the_artifact -v` |
| 查看冒烟记录 | `python3 -c "from core.store import RunStore; s=RunStore('runs/smoke/crucible.db'); print(s.count())"` |
| M1 全链路（首次） | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only` |
| M1 复用基线 | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --baseline-run-id <id> --quantize-only` |
| M2 三方法矩阵 | 依次 `--method baseline` → `rtn` → `gptq` → `compare`（`ci/m2_methods.py`，`--group-size 64/128` 可选） |
| M4 AWQ 实测 | 同 workdir 依次 `--method baseline` → `awq` → `compare`，例如 `.venv/bin/python -m ci.m2_methods --method awq --workdir runs/m4-awq`（约 35 min） |
| 插件模板冒烟 | `python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke` |
| 恢复率门禁 | `python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json`（可选 `--min-recovery <float>`） |
| 报告导出 | `python3 -m api.report --db runs/m4-awq/crucible.db --out runs/m4-awq/report.md`（`--format json` 可选） |
| M6 多 seed 矩阵 | 每 seed 独立 workdir 跑 baseline → gptq → compare：`--seed 7/13/42 --shuffle-by-seed --workdir runs/m6/wikitext2-seed<N>`（开关默认关闭，复现 M6 须显式开启） |
| M6 第二数据集 | 追加 `--eval-dataset Salesforce/wikitext --eval-dataset-config wikitext-103-v1`（锁同 revision，窗口仍 64×512） |
| 离散度报告 | `python3 -m api.report --db runs/m6/wikitext2-seed7/crucible.db --out runs/m6/dispersion-report.md --dispersion-root runs/m6` |
| M7 逐层真值重评 | `.venv/bin/python -m ci.m2_methods --workdir runs/m6/wikitext2-seed7 --resume-state runs/m6/wikitext2-seed7/phase_quantize_gptq.json --seed 7 --shuffle-by-seed`（复用已量化产物，只在新进程 validate + evaluate，写 `metrics.diagnostic.layer_error`） |
| M8 云端 7B 评测 | `scripts/m8_cloud.sh env` / `run baseline\|rtn\|gptq\|awq\|compare` / `fetch`；凭据从仓库外环境变量读取（`M8_HOST` / `M8_PORT` / `M8_USER` / `M8_KEY`）；无卡模式用 `M8_NO_GPU=1` 只装依赖，GPU 模式以 `HF_HUB_OFFLINE=1` 用离线缓存跑评测 |
| 装面板依赖 | `.venv/bin/pip install -r requirements-web.txt`；`cd web && npm install` |
| 启动面板 API | `.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000` |
| 前端组件测试 | `cd web && npm test`（Node ≥ 18） |
| 本地看面板 | `cd web && python3 -m http.server 8080` → `http://localhost:8080/index.html` |

## 边界

质量结论只在本机 3B + wikitext2 实测范围内成立；M8 的 7B 另算，7B 与 3B 不混算。CPU 与 GPU 效率口径分列，不进同一张 Pareto 图。单次结果不写成普遍结论。

以下已裁决不做：vLLM 专用 kernel、GGUF 量化生产（本项目只做产物黑盒接入）、逐层 FP16↔量化重建误差（M7 / M8 都是 baseline-free 代理）、覆盖率采集。逐层 FP16 对照真值 ⚠️ 未采集，M0 验收报告 ⚠️ 未归档。

后续阶段与当前进度见 `docs/状态.md`；原始方案里程碑见 `docs/设计方案.md` §10（止于 M5）。

## 文档

- 系统规格：`docs/设计方案.md`
- 流程、红线、DoD：`docs/执行手册.md`
- 当前进度：`docs/状态.md`
- 结项总结报告：[docs/记录/验收报告/结项总览.md](docs/记录/验收报告/结项总览.md)
- 实测数据与来源：`docs/记录/数据源手册.md`
- 贡献方式：`CONTRIBUTING.md`
- 许可证：Apache-2.0（见 `LICENSE`）
