# Crucible

本地优先的 LLM 量化实验台。回答一个问题：一个量化方案比基线好吗、为什么、别人能不能原样重跑。

> **当前版本**：v0.1.0（M0 规格与骨架）· **对应 tag**：`v0.1.0`
> **状态**：⚠️ 仅流水线骨架；没有真实量化算法、没有 GPU 路径、没有质量指标。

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

无需 `pip install`：所有模块从仓库根以 `python3 -m ...` 运行。`pyproject.toml` 为后续打包预留，M0 未验证安装流程。

## 目录

| 目录 | 职责 |
|---|---|
| `core/` | Run Record schema、canonical hash、SQLite RunStore |
| `methods/` | `MethodAdapter` 契约、`RunContext` / `MethodMeta` / `ArtifactRef` |
| `backends/` | llmcompressor / gguf_llamacpp / prebuilt 适配（M1 起接入） |
| `runners/` | quantize → validate → evaluate → compare 编排 |
| `eval/` | lm-evaluation-harness 封装与指标采集（M1 起接入） |
| `registry/` | 模型、校准集、产物缓存（M1 起接入） |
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

## M0 未覆盖

真实量化算法、llmcompressor / llama.cpp 接入、GPU 实测、质量指标、3B/7B 基准、API 与 UI。后续里程碑见 `docs/设计方案.md` §10。

## 文档与许可

- 系统规格：`docs/设计方案.md`
- 流程、红线、DoD：`docs/执行手册.md`
- 当前进度：`docs/状态.md`
- 贡献方式：`CONTRIBUTING.md`
- 许可证：Apache-2.0（见 `LICENSE`）
