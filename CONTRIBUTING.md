# 贡献指南

> **当前版本**：v0.12 · **对应 tag**：`v0.10.0` · **更新日期**：2026-11-29
> 给 Agent 的仓库规约在根目录 `CODEBUDDY.md`，本文只写人参与的路径。

## 环境

- Python ≥ 3.10；M0 冒烟与单测零第三方依赖，纯 CPU；
- M1 真实量化使用独立 `.venv`，版本锁见 `requirements-m1.txt`（torch cu128 / transformers 5.21 / llmcompressor 0.15）；
- 实测环境为 RTX 5060 Laptop 8 GB（sm_120），CUDA 12.8 wheel；其他卡需自行验证。
- M3 面板另需 Node ≥ 18：Python 侧 `fastapi` / `uvicorn` / `httpx` 见 `requirements-web.txt`，前端 `react` / `react-dom` / `echarts` 见 `web/package.json`（`cd web && npm install`；`package-lock.json` 与 `node_modules/` 不入库）。

## 运行与测试

```bash
# 冒烟：四阶段跑通并落 Run Record（零依赖）
python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64

# 全部测试（M10 实测 154 个，系统 python 默认 skip 6 = 1 GPU + 4 HTTP + 1 numpy）
python3 -m unittest discover -s tests -t . -v

# 单个测试
python3 -m unittest tests.test_hashing.HashingTest.test_recipe_hash_ignores_key_order -v

# GPU 测试（显式开关；需 .venv）
CRUCIBLE_GPU_TESTS=1 .venv/bin/python -m unittest tests.test_m1_gpu -v

# M1 全链路（首次会下载约 6 GB 模型）
.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only

# M2 三方法矩阵（FP16/RTN/GPTQ 同协议）
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method rtn      --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method gptq     --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method compare  --workdir runs/m2-methods

# M3 面板：API + 前端组件测试
.venv/bin/pip install -r requirements-web.txt
cd web && npm install && npm test
.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000

# M4：AWQ、插件模板、恢复率门禁、报告导出
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m4-awq
.venv/bin/python -m ci.m2_methods --method awq --workdir runs/m4-awq
.venv/bin/python -m ci.m2_methods --method compare --workdir runs/m4-awq
python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke
python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json
python3 -m api.report --db runs/m4-awq/crucible.db --out runs/m4-awq/report.md

# M6：3 seed × 2 数据集离散度（每 seed 独立 workdir，先 baseline 再 gptq 再 compare）
.venv/bin/python -m ci.m2_methods --method baseline --seed 7 --shuffle-by-seed --workdir runs/m6/wikitext2-seed7
.venv/bin/python -m ci.m2_methods --method gptq     --seed 7 --shuffle-by-seed --workdir runs/m6/wikitext2-seed7
.venv/bin/python -m ci.m2_methods --method compare  --seed 7 --shuffle-by-seed --workdir runs/m6/wikitext2-seed7
# 第二数据集：追加 --eval-dataset Salesforce/wikitext --eval-dataset-config wikitext-103-v1
python3 -m api.report --db runs/m6/wikitext2-seed7/crucible.db \
  --out runs/m6/dispersion-report.md --dispersion-root runs/m6

# M5：GGUF 黑盒产物接入（需自备 llama.cpp 与 GGUF；不生产 GGUF）
.venv/bin/python -m ci.m5_gguf --gguf <x.gguf> --model-id <GGUF repo> --revision <commit> \
  --tokenizer-path <FP16 snapshot> --tokenizer-model-id <FP16 id> --tokenizer-revision <commit> \
  --lib-dir <llama.cpp 目录> --workdir runs/m5-gguf --device cpu
# M7：复用已量化产物只重评，采集 metrics.diagnostic.layer_error
.venv/bin/python -m ci.m2_methods --workdir runs/m6/wikitext2-seed7 \
  --resume-state runs/m6/wikitext2-seed7/phase_quantize_gptq.json --seed 7 --shuffle-by-seed

# M8：云端 7B（凭据只放仓库外 env 文件，不入库）
# 无卡模式准备：M8_NO_GPU=1 scripts/m8_cloud.sh env（装依赖 / 校验，不跑阶段）
source ~/.config/crucible/m8.env
scripts/m8_cloud.sh upload
scripts/m8_cloud.sh env                    # GPU 模式：校验 4090 / CUDA
HF_HUB_OFFLINE=1 scripts/m8_cloud.sh run baseline
HF_HUB_OFFLINE=1 scripts/m8_cloud.sh run gptq --group-size 64
scripts/m8_cloud.sh fetch                  # 每阶段后立即回传证据

# 社区结果校验（stdlib，不写 RunStore）
python3 -m ci.community_results tests/fixtures/community_result.json
```

默认 `python3` 只跑 stdlib 单测；涉及 torch / transformers 的路径必须用 `.venv/bin/python`。

## 门禁

- 测试全绿，且冒烟产出非空的 Run Record 与 compare 输出；
- 单测通过不能替代端到端证据；
- 失败 / 中断的 Run 必须保留；不得删除已有 Run Record；
- 命令、版本、指标只写实测结果；估算标 ⚠️ 并注明「推算，待实测」；
- CPU 与 GPU 效率口径分列，不混入同一张 Pareto 图。

## 提交规范

- 一个 commit 一类改动（骨架 / 功能 / 测试 / 文档分开）；
- 不使用 `git add -A`，按路径显式加入；
- 禁止 `git clean -fd`；删除文件前先列清单并取得确认；
- tag 只由代码里程碑触发，纯文档刷新不打新 tag；
- 代码、配置项、CLI 输出、Run Record 字段名用英文；说明文档用中文，`README.md` 为权威，英文 `README.en.md` 不产生新结论；
- GGUF 只做黑盒产物接入（🔒 2026-11-25 裁决），不自实现 GGUF 量化生产；CPU 与 GPU 的 backend 分列。

## 贡献一个方法

一个贡献 = 一个实现 `MethodAdapter` 的 Python 文件 + 一份 recipe + 一组冒烟测试：

```python
class MyMethod:
    name = "my-method"
    visibility = "whitebox"          # 或 "blackbox"
    backend = "custom"               # llmcompressor / gguf_llamacpp / prebuilt

    def describe(self, ctx): ...     # -> MethodMeta
    def produce(self, ctx): ...      # -> ArtifactRef
```

把产物写入 `ctx.workdir/artifacts/`：单文件用 `methods.save_artifact`，目录（如 compressed-tensors）用 `methods.save_artifact_dir`，两者都得到内容寻址的 `ArtifactRef`；
黑盒方法不实现量化，直接返回已有产物的引用。评测层不区分白盒 / 黑盒。可直接复制 `ci/plugin_template/example_adapter.py`：adapter、recipe 与 CLI 在一个文件里，配 `tests/test_plugin_template.py` 冒烟测试；接入不改 `MethodAdapter` 契约与 L4 schema。

## 文档分工

| 想回答的问题 | 去哪 |
|---|---|
| 系统怎么设计 | `docs/设计方案.md` |
| 流程、红线、验收口径 | `docs/执行手册.md` |
| 当前进度与下一步 | `docs/状态.md` |
| 为什么这么定 | `docs/决策台账.md` |
| 文档版本与 tag 对齐 | `docs/文档维护日志.md` |
| 结项总结报告 | `docs/记录/验收报告/结项总览.md` |
