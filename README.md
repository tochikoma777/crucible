# Crucible

本地优先的 LLM 量化实验台。回答一个问题：一个量化方案比基线好吗、为什么、别人能不能原样重跑。

> **当前版本**：v0.2.0（M1 单方案全链路）· **对应 tag**：`v0.2.0`
> **状态**：M0 骨架 + M1 一个真实白盒方法（llmcompressor W4A16 RTN）在 3B 模型上跑通；质量结论仅限本机实测，见下文。

## 5 分钟上手

要求：Python ≥ 3.10，纯 CPU，零第三方依赖。把仓库放到本地后，在仓库根目录执行：

```bash
python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64
```

命令会打印四份 Run Record JSON 和一份 compare 视图数据，并写出：

- `runs/smoke/artifacts/<sha256>.json` — 内容寻址的产物；
- `runs/smoke/crucible.db` — SQLite RunStore。

> 这是**接线冒烟**：权重来自固定 seed 的随机数并做 4-bit 取整，只验证
> quantize → validate → evaluate → compare 四阶段与记录落库，不代表任何量化方案的效果。

## 常用命令

| 目的 | 命令 |
|---|---|
| 跑冒烟 | `python3 -m ci.tiny_model --workdir runs/smoke` |
| 跑全部测试 | `python3 -m unittest discover -s tests -t . -v` |
| 跑单个测试 | `python3 -m unittest tests.test_pipeline.PipelineTest.test_rerun_is_idempotent_for_the_artifact -v` |
| 查看冒烟记录 | `python3 -c "from core.store import RunStore; s=RunStore('runs/smoke/crucible.db'); print(s.count())"` |
| M1 全链路（首次） | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only` |
| M1 复用基线 | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --baseline-run-id <id> --quantize-only` |

M1 依赖与版本见 `requirements-m1.txt`；模型与数据源、实测数字见 `docs/记录/数据源手册.md`。

无需 `pip install`：所有模块从仓库根以 `python3 -m ...` 运行。`pyproject.toml` 为后续打包预留，M0 未验证安装流程。

## 目录

| 目录 | 职责 |
|---|---|
| `core/` | Run Record schema、canonical hash、SQLite RunStore |
| `methods/` | `MethodAdapter` 契约、`RunContext` / `MethodMeta` / `ArtifactRef` |
| `backends/` | llmcompressor W4A16（RTN）与 prebuilt 黑盒适配 |
| `runners/` | quantize → validate → evaluate → compare 编排；支持目录产物与基线恢复率 |
| `eval/` | PPL（wikitext2）+ 生成效率探针；进程隔离评估 |
| `registry/` | 模型、校准集、产物缓存（M1 已有 CalibrationManifest） |
| `env/` | 硬件探测与 VRAM 预算（M1 起接入） |
| `api/` `web/` | FastAPI 与 React 面板（M3 起接入） |
| `ci/` | 冒烟回归；当前含 tiny 随机模型冒烟 |
| `tests/` | stdlib unittest 测试 |
| `docs/` | 设计、执行、决策、状态与任务卡 |

## 流水线

```
quantize → validate → evaluate → compare
```

- 黑盒方法（`prebuilt` / `gguf_llamacpp`）跳过 quantize，直接引用已有产物。
- 阶段失败写 `status=failed`，中断写 `status=interrupted`，记录都不删除。
- 同一 recipe + 同一环境的重复调用返回同一 `ArtifactRef`；产物路径与文件名由 sha256 决定。

## M1 单方案全链路（本机实测）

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

⚠️ RTN 是无误差补偿的弱基线，0.725 是负结果，不是 W4A16 的普遍结论；GPTQ 对照放在 M2。3× 而不是 4× 是因为 `lm_head`/词嵌入（tied，约 0.62 GB）保留 BF16，Linear 实际约 4.125 bit/weight；峰值显存是 HF compressed-tensors **反量化后**的 BF16 足迹，不代表 4-bit kernel。效率数字受 CPU offload 影响，与 FP16 不同配置，只作量级参考。失败与中断的 Run 均保留在 `runs/m1-qwen3b/crucible.db`。

## M1 未覆盖

GPTQ 对照、vLLM 专用 kernel、7B 正式评测、多方法矩阵、UI / API、GGUF 量化生产。后续里程碑见 `docs/设计方案.md` §10。

## 文档与许可

- 系统规格：`docs/设计方案.md`
- 流程、红线、DoD：`docs/执行手册.md`
- 当前进度：`docs/状态.md`
- 贡献方式：`CONTRIBUTING.md`
- 许可证：Apache-2.0（见 `LICENSE`）
