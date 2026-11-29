# Crucible

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Tag](https://img.shields.io/badge/tag-v0.9.0-green)

本地跑 LLM 量化实验的实验台。

量化、验证、评测、对比走同一条流水线。每次运行的配方、环境、指标和产物路径写进 Run Record，失败的运行也留着。

**M9 已结项**（`v0.9.0`）；M10 UI 完善已合入，目标 tag `v0.10.0`。[English](README.en.md)

```mermaid
flowchart LR
    W["白盒：RTN / GPTQ / AWQ（W4A16）"] --> P["quantize → validate → evaluate → compare"]
    B["黑盒：FP16 基线 / GGUF（llama.cpp）"] -. 跳过 quantize .-> P
    P --> R[("Run Record / crucible.db")]
    R --> U["面板：Pareto / bitwidth / 逐层 / 血缘"]
```

## 亮点

- 四种方案走同一条协议：RTN、GPTQ、AWQ（W4A16）与 FP16 黑盒基线。
- 白盒黑盒同一套协议；GGUF 产物经 llama.cpp 接入，不自己做量化生产。
- 多 seed 与第二数据集测离散度，逐层误差定位掉点在哪一层。
- React + ECharts 面板，四类图都能点回那次运行。
- 加一个方法 = 一个 Python 文件 + 一份 recipe + 一组冒烟测试。

## 五分钟上手

Python 3.10+、纯 CPU、零第三方依赖：

```bash
python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64
```

输出四份 Run Record 和一份 compare 视图，写入 `runs/smoke/crucible.db`。权重是固定 seed 的随机数做 4-bit 取整，只验证四阶段能跑通，不代表任何量化效果。

## 跑真实量化

需要 Python 3.13 + CUDA 12.8 wheel（依赖锁在 `requirements-m1.txt`）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-m1.txt
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method rtn      --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method gptq     --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method compare  --workdir runs/m2-methods
```

> 本机（WSL2）下载模型或数据集时，命令前加 `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1`。换显卡要重装对应的 cu128 wheel。

## 实测结果

PPL 越低越好，恢复率越高越好。恢复率均相对同模型 FP16 基线，不跨模型对比。峰值显存是 HF 反量化后的 BF16 足迹，不是 4-bit kernel 的占用。

**3B · Qwen2.5-3B-Instruct · wikitext2 64×512 · 8 GiB 显卡**

| 方法                |     PPL | 恢复率 | 权重    | 量化耗时 |
|---------------------|---------|--------|---------|----------|
| FP16 基线           | 11.1320 | 1.0000 | 5.76 GiB | —        |
| W4A16 RTN（g128）   | 15.3553 | 0.7250 | 1.92 GiB | 136 s    |
| W4A16 GPTQ（g128）  | 11.8024 | 0.9432 | 1.92 GiB | 349 s    |
| W4A16 GPTQ（g64）   | 11.6266 | 0.9575 | 1.96 GiB | 365 s    |
| W4A16 AWQ（g128，ASYM） | 12.0755 | 0.9219 | 1.93 GiB | 2091.7 s |

**7B · Qwen2.5-7B-Instruct · 同协议 · 24 GiB 云卡**

| 方法                |     PPL | 恢复率 | 权重    | 量化耗时 |
|---------------------|---------|--------|---------|----------|
| FP16 基线           |  9.4815 | 1.0000 | 14.20 GiB | —      |
| W4A16 RTN（g128）   | 10.2242 | 0.9274 | 5.18 GiB | 55.1 s   |
| W4A16 GPTQ（g128）  |  9.9303 | 0.9548 | 5.18 GiB | 126.1 s  |
| W4A16 GPTQ（g64）   |  9.8714 | 0.9605 | 5.27 GiB | 126.4 s  |
| W4A16 AWQ（g128，ASYM） | 9.8973 | 0.9580 | 5.20 GiB | 270.3 s  |

读表口径：

- RTN 没有误差补偿，3B 的 0.725 是 RTN 下限，不是 W4A16 的结论；同协议 GPTQ 提到 0.943 / 0.958。
- AWQ 用 `scheme="W4A16_ASYM"`，与 RTN / GPTQ 的对称 W4A16 有 scheme 差异。
- 8 GiB 本机跑 7B FP16 需 offload，单次评测 3.3 小时；RTN 量化成功但评测 OOM，因此本机没有可用的 7B 白盒 PPL。24 GiB 云卡下所有方法都能跑，实际扣费约 9 元（无卡模式只做下载校验，GPU 模式只跑评测）。

**GGUF · 3B · Q4_K_M**

| 运行 | backend             |     PPL | 恢复率 | 权重    |
|------|---------------------|---------|--------|---------|
| CPU  | `gguf_llamacpp_cpu` | 11.7177 | 0.9500 | 1.96 GiB |
| GPU  | `gguf_llamacpp`     | 11.6537 | 0.9552 | 1.96 GiB |

只接入用户提供的 GGUF 产物，不生产 GGUF。PPL 直调 llama.cpp 动态库，ctypes ABI 按 build `b12359-b1b770d90` 钉死，换版本须重验。

多 seed（7 / 13 / 42）与 wikitext103 的组内极差：wikitext2 PPL 0.0125 / 恢复率 0.0010，wikitext103 PPL 0.0468 / 恢复率 0.0039。逐层诊断写入 `metrics.diagnostic.layer_error`，36 层，范围 0.264659–19.305201，run `7e03c6c47c05876c74cb0743`。口径与全部 run_id 见 `docs/记录/数据源手册.md`。

## 面板

```bash
.venv/bin/pip install -r requirements-web.txt
cd web && npm install
.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
# 另一个终端
cd web && python3 -m http.server 8080
```

`GET /runs`、`GET /runs/{run_id}`、`GET /charts`；用 `CRUCIBLE_DB=<db>` 选库，默认 `runs/m2-methods/crucible.db`。四类图：Pareto、bitwidth、逐层敏感度、Run 血缘。前端只读 `api/contract.py` 的 JSON，不读 SQLite 原始表。

![Crucible 面板：筛选栏、Pareto、bitwidth 与逐层敏感度热力](docs/记录/验收报告/assets/panel-m10.png)

面板支持按 stage / status 筛选与条数上限，按 run_id / 模型 / adapter 子串搜索，按创建时间或恢复率升降序排序；点图或列表下钻到 Run 血缘。Pareto 权重用 GiB，bitwidth 按 bit 分组，逐层图单 adapter 折线、多 adapter 5%–95% 分位热力；窄屏单列布局，可切换深浅主题，导出当前视图 JSON（Markdown 报告仍走 `api/report.py`）。

点任意数据点会下钻到该次 Run 的完整血缘（recipe、环境、校准集、seed、指标、产物路径）。第四类「Run 血缘」以详情面板呈现，点图或列表都会切到对应 Run。

## 加一个方法

复制 `ci/plugin_template/example_adapter.py`，改名 adapter、RECIPE、KIND，配一个冒烟测试即可。外部结果用 `crucible-community-result/1` 交换，校验器是纯 stdlib，不写回 RunStore。

## 命令速查

| 目的             | 命令                                                                                       |
|------------------|--------------------------------------------------------------------------------------------|
| 冒烟             | `python3 -m ci.tiny_model --workdir runs/smoke`                                             |
| 全部测试         | `python3 -m unittest discover -s tests -t . -v`                                             |
| 单个测试         | `python3 -m unittest tests.test_pipeline.PipelineTest.test_rerun_is_idempotent_for_the_artifact -v` |
| 查冒烟记录       | `python3 -c "from core.store import RunStore; print(RunStore('runs/smoke/crucible.db').count())"` |
| M1 全链路        | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only`              |
| M2 矩阵          | `--method baseline` → `rtn` → `gptq` → `compare`（`ci/m2_methods.py`，`--group-size 64/128`）  |
| M4 AWQ           | 同 workdir 依次 `--method baseline` → `awq` → `compare`                                     |
| 插件冒烟         | `python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke`                 |
| 恢复率门禁       | `python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json`                  |
| 报告导出         | `python3 -m api.report --db runs/m4-awq/crucible.db --out runs/m4-awq/report.md`             |
| M6 多 seed       | 每 seed 独立 workdir，`--seed 7/13/42 --shuffle-by-seed`，依次 baseline → gptq → compare     |
| M6 第二数据集    | 追加 `--eval-dataset Salesforce/wikitext --eval-dataset-config wikitext-103-v1`             |
| 离散度报告       | `python3 -m api.report --db runs/m6/wikitext2-seed7/crucible.db --out runs/m6/dispersion-report.md --dispersion-root runs/m6` |
| M7 逐层重评      | `.venv/bin/python -m ci.m2_methods --workdir runs/m6/wikitext2-seed7 --resume-state runs/m6/wikitext2-seed7/phase_quantize_gptq.json --seed 7 --shuffle-by-seed` |
| M8 云端 7B       | `scripts/m8_cloud.sh env` / `run <method>` / `fetch`；凭据只读 `M8_HOST` / `M8_PORT` / `M8_USER` / `M8_KEY` |
| 前端测试         | `cd web && npm test`                                                                       |

## 边界

- 3B 与 7B 不混算；恢复率相对各自 FP16 基线。
- CPU 与 GPU 效率分列，不进同一张 Pareto 图；单次结果不写成普遍结论。
- 已裁决不做：vLLM kernel、GGUF 量化生产、逐层 FP16 重建误差、覆盖率采集；M0 验收报告未归档。
- 面板只读，不支持编辑 Run Record；Markdown 报告仍由 `api/report.py` 生成，界面导出为当前视图 JSON。

## 文档

| 文档                                     | 用途                     |
|------------------------------------------|--------------------------|
| `docs/设计方案.md`                       | 系统规格                 |
| `docs/执行手册.md`                       | 流程、红线、验收口径     |
| `docs/记录/数据源手册.md`                | 全部实测数字与 run_id    |
| `docs/状态.md`                           | 当前进度                 |
| `docs/记录/验收报告/结项总览.md`         | 结项总结报告             |
| `CONTRIBUTING.md`                        | 贡献方式                 |

## 许可

Apache-2.0，见 `LICENSE`。
