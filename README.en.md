# Crucible

A local-first bench for LLM quantization experiments. It answers three questions about a quantization scheme: is it better than the baseline, why, and can someone else rerun it exactly?

> **Version**: v0.9.0 (M8 cloud 7B white-box evaluation) · **Tag**: `v0.9.0`
> **State**: M0 skeleton + M1 (RTN) + M2 (FP16 / RTN / GPTQ matrix) + M3 dashboard v1 + M4 extension and CI (AWQ, plugin template, PR gate, report export) + M5 (GGUF black-box intake, community result schema) + M6 (3 seeds × 2 datasets dispersion, seed effectiveness, derived view) + M7 (per-layer sensitivity collection and panel consumption) + M8 (cloud 7B white-box matrix, 3B no-offload control). Quality conclusions come from measured runs; see below.

The Chinese `README.md` is authoritative. This file adds no conclusions of its own.

## 5-minute start

Requirements: Python >= 3.10, CPU only, no third-party dependencies. From the repository root:

```bash
python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64
```

The command prints four Run Record JSON files and one compare view, and writes:

- `runs/smoke/artifacts/<sha256>.json`: content-addressed artifacts;
- `runs/smoke/crucible.db`: the SQLite RunStore.

> This is a **wiring smoke test**. Weights come from a fixed-seed random generator rounded to 4 bit. It only proves the `quantize -> validate -> evaluate -> compare` stages run and records land in the store. It says nothing about any quantization scheme.

## Common commands

| Goal | Command |
|---|---|
| Smoke test | `python3 -m ci.tiny_model --workdir runs/smoke` |
| All tests | `python3 -m unittest discover -s tests -t . -v` |
| One test | `python3 -m unittest tests.test_pipeline.PipelineTest.test_rerun_is_idempotent_for_the_artifact -v` |
| Count smoke records | `python3 -c "from core.store import RunStore; s=RunStore('runs/smoke/crucible.db'); print(s.count())"` |
| M1 end to end (first run) | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only` |
| M1, reuse baseline | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --baseline-run-id <id> --quantize-only` |
| M2 three-method matrix | run in order: `--method baseline` -> `rtn` -> `gptq` -> `compare` (`ci/m2_methods.py`, optional `--group-size 64/128`) |
| M4 AWQ | same workdir, `--method baseline` -> `awq` -> `compare`, e.g. `.venv/bin/python -m ci.m2_methods --method awq --workdir runs/m4-awq` (about 35 min) |
| Plugin template smoke | `python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke` |
| Recovery gate | `python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json` (optional `--min-recovery <float>`) |
| Report export | `python3 -m api.report --db runs/m4-awq/crucible.db --out runs/m4-awq/report.md` (optional `--format json`) |
| M6 multi-seed matrix | one workdir per seed, run baseline -> gptq -> compare: `--seed 7/13/42 --shuffle-by-seed --workdir runs/m6/wikitext2-seed<N>` (opt-in; default off to preserve M0-M5 reproducibility) |
| M6 second dataset | add `--eval-dataset Salesforce/wikitext --eval-dataset-config wikitext-103-v1` (same locked revision, 64x512 windows) |
| Dispersion report | `python3 -m api.report --db runs/m6/wikitext2-seed7/crucible.db --out runs/m6/dispersion-report.md --dispersion-root runs/m6` |
| M7 per-layer re-evaluation | `.venv/bin/python -m ci.m2_methods --workdir runs/m6/wikitext2-seed7 --resume-state runs/m6/wikitext2-seed7/phase_quantize_gptq.json --seed 7 --shuffle-by-seed` (reuse the quantized artifact; validate + evaluate in a fresh process, writing `metrics.diagnostic.layer_error`) |
| Dashboard dependencies | `.venv/bin/pip install -r requirements-web.txt`; `cd web && npm install` |
| Dashboard API | `.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000` |
| Frontend tests | `cd web && npm test` (Node >= 18) |
| View the dashboard | `cd web && python3 -m http.server 8080` -> `http://localhost:8080/index.html` |

M1 dependencies and pinned versions are in `requirements-m1.txt`. Models, data sources and measured numbers are in `docs/记录/数据源手册.md`.

No `pip install` of Crucible itself is needed: every module runs from the repository root as `python3 -m ...`. `pyproject.toml` is reserved for future packaging; the install flow has not been verified.

## Layout

| Directory | Role |
|---|---|
| `core/` | Run Record schema, canonical hash, SQLite RunStore |
| `methods/` | `MethodAdapter` contract; `RunContext` / `MethodMeta` / `ArtifactRef` |
| `backends/` | llmcompressor W4A16 (RTN / GPTQ / AWQ), prebuilt and GGUF black-box adapters |
| `runners/` | quantize -> validate -> evaluate -> compare orchestration; directory artifacts, baseline recovery |
| `eval/` | PPL (wikitext2) and generation-efficiency probe; isolated evaluation; llama.cpp engine |
| `registry/` | Model, calibration-set and artifact caches (CalibrationManifest since M1) |
| `env/` | Hardware probe and VRAM budget (planned; not implemented) |
| `api/` `web/` | FastAPI serving Run Record JSON and chart views; React + ECharts dashboard with drill-down (M3) |
| `ci/` | Regression scripts: tiny random-model smoke, M1 single method, M2 matrix, M5 GGUF intake, community result schema |
| `tests/` | stdlib `unittest` tests |
| `docs/` | Design, execution handbook, decision ledger, state and task cards (Chinese) |

## Pipeline

```
quantize -> validate -> evaluate -> compare
```

- Black-box methods (`prebuilt`, `gguf_llamacpp`) skip quantize and reference an existing artifact.
- A failed stage writes `status=failed`, an interrupted one `status=interrupted`. Records are never deleted.
- The same recipe in the same environment returns the same `ArtifactRef`; artifact paths and file names are derived from the sha256.

## Measured results (one machine)

Environment for everything below: RTX 5060 Laptop 8 GB (sm_120), WSL2, Python 3.13. Model: Qwen2.5-3B-Instruct pinned at commit `aa8e7253…`. Protocol: first 64 x 512 tokens of the wikitext2 test split, HF tokenizer, evaluation in an isolated process.

### M1: one method end to end

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-m1.txt
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  .venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only
```

| Metric | FP16 | W4A16 RTN |
|---|---|---|
| PPL | 11.1320 | 15.3553 |
| Recovery | 1.000 | **0.7250** |
| Weight size | 5.76 GiB | 1.92 GiB |
| Peak GPU memory | 6.34 GiB | 6.09 GiB (dequantized) |

Recovery is `1 - (ppl_method - ppl_fp16) / ppl_fp16`, derived from real PPL; it is not a stored field.

RTN is a weak baseline with no error compensation. 0.725 is a negative result for RTN, not a statement about W4A16 in general; the GPTQ control is in M2. The size is about 3x rather than 4x smaller because `lm_head` and the embedding (tied, about 0.62 GB) stay in BF16, so Linear layers are actually about 4.125 bit/weight. Peak memory is the BF16 footprint **after** HF compressed-tensors dequantization, not a 4-bit kernel. Efficiency numbers are affected by CPU offload and use a different configuration from FP16; read them as order of magnitude only. Failed and interrupted runs are kept in `runs/m1-qwen3b/crucible.db`.

### M2: several methods under one protocol

Same Qwen2.5-3B-Instruct, same protocol (`max_memory={0:5GiB,cpu:8GiB}`, wikitext2 64 x 512), FP16 / RTN / GPTQ in one matrix.

```bash
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method rtn      --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method gptq     --workdir runs/m2-methods   # or --group-size 64
.venv/bin/python -m ci.m2_methods --method compare  --workdir runs/m2-methods
```

| Method | PPL | Recovery | Weights | Quantization time |
|---|---|---|---|---|
| FP16 baseline | 11.1320 | 1.0 | 5.76 GiB | — |
| W4A16 RTN (g128) | 15.3553 | 0.7250 | 1.92 GiB | 136 s |
| W4A16 GPTQ (g128) | 11.8024 | **0.9432** | 1.92 GiB | 349 s |
| W4A16 GPTQ (g64) | 11.6266 | **0.9575** | 1.96 GiB | 365 s |

GPTQ lifts recovery from RTN's 0.725 to 0.943 (g128) / 0.958 (g64): M1's 0.725 is the floor of the RTN method, not a property of W4A16 or of the protocol. Peak memory is still the dequantized footprint; TTFT and tok/s are noisy and are order of magnitude only.

### M3: dashboard v1

L5 reads from `RunStore`. `api/` serves L4 Run Record JSON and chart views; `web/` renders four chart types with React + ECharts and drills down from a point to a run. The frontend never reads SQLite directly.

```bash
.venv/bin/pip install -r requirements-web.txt
cd web && npm install
# terminal A: API
.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
# terminal B: page (Node >= 18 is only needed for tests)
python3 -m http.server 8080
```

- Endpoints: `GET /runs`, `GET /runs/{run_id}`, `GET /charts`. Select a database with `CRUCIBLE_DB=<db>` or `?db=<db>` (default `runs/m2-methods/crucible.db`).
- Four charts: Pareto (`recovery` x `weight_bytes`, grouped by `execution.backend`), bitwidth (`bits` x `recovery`), per-layer sensitivity heatmap (reads real `layer_error` values since M7, drills down to the run; falls back to mock only when no ground truth exists, flagged ⚠️), run lineage (drill down from a point to one run's full chain).
- `recovery` is derived from real PPL by `eval/recovery.py`; `bits` is derived from `adapter_name`. Neither is a stored Run Record field and `api/` never writes them back to the schema.

### M4: extension and CI

A third white-box method, AWQ W4A16, measured under the M2 protocol (`max_memory={0:5GiB,cpu:8GiB}`, wikitext2 64 x 512). In llmcompressor 0.15 AWQ is a two-step recipe, `transform.AWQModifier` + `QuantizationModifier(scheme="W4A16_ASYM")`, which differs in scheme from the symmetric W4A16 of RTN / GPTQ.

```bash
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m4-awq
.venv/bin/python -m ci.m2_methods --method awq      --workdir runs/m4-awq
.venv/bin/python -m ci.m2_methods --method compare  --workdir runs/m4-awq
python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke
python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json
python3 -m api.report --db runs/m4-awq/crucible.db --out runs/m4-awq/report.md
```

| Method | PPL | Recovery | Weight size | Quantization time |
|---|---|---|---|---|
| FP16 baseline | 11.1320 | 1.0 | 5.76 GiB | — |
| W4A16 AWQ (g128, ASYM) | 12.0755 | **0.9219** | 1.93 GiB | 2091.7 s |

AWQ beats RTN's 0.725 but does not improve on M2's GPTQ at 0.943 (g128) / 0.958 (g64). Quantization took about 35 min on the 8 GiB card. Report export contains a method x metric matrix and run lineage (recipe / config hash, environment digest, calibration set, seed, metrics, artifact paths).

The PR workflow is `.github/workflows/pr-smoke.yml`. It runs the stdlib tests, the CPU smoke and the recovery gate on every PR to `main`.


## M5: formal evaluation, GGUF intake and community results

### 7B formal evaluation

Qwen2.5-7B-Instruct, pinned at `a09a35458c702b33eeacc393d103063234e8bc28`, under the same protocol (wikitext2 test, 64 x 512, HF tokenizer, isolated process). On this 8 GiB card it needs `max_memory={0:7GiB,cpu:9GiB}` with CPU offload; that differs from the 3B config (`{0:5GiB,cpu:8GiB}`), so only compare within the same model.

```bash
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m5-7b \
  --model-id Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --gpu-memory 7GiB --cpu-memory 9GiB --recipe-prefix qwen2.5-7b
```

| Method | PPL (64 x 512 = 32768 tokens) | Weights | Peak VRAM | Load | PPL time | Generation |
|---|---|---|---|---|---|---|
| FP16 baseline | **9.4774** | 14.20 GiB | 6.99 GiB | 85.3 s | 11780 s (3.27 h) | 0.012 tok/s, TTFT 133 s |

⚠️ With CPU offload on an 8 GiB card one evaluation takes 3.3 hours and the generation probe is barely usable (tpot 77 s/token). These are measured values, not a claim that the configuration is practical. The 7B PPL is not comparable with the 3B PPL; recovery is never mixed across model sizes. The baseline skips quantization (`prebuilt-fp16`). Failed and interrupted runs are kept.

The white-box RTN (g128) control **quantized successfully** under the same protocol (504.8 s, 5.56 GB artifact), but both evaluation attempts (in-process and isolated worker) hit CUDA OOM while `compressed-tensors` dequantizes the 7B model on this 8 GiB card. There is therefore **no 7B white-box PPL / recovery number (⚠️)**: what is missing is the evaluation, not the quantized artifact. Failed runs are kept in `runs/m5-7b/crucible.db`.

### GGUF as a black-box artifact (3B)

User-supplied `qwen2.5-3b-instruct-q4_k_m.gguf` from Qwen/Qwen2.5-3B-Instruct-GGUF, pinned at `7dabda4d13d513e3e842b20f0d435c732f172cbe` (sha256 `626b4a6678b8…`); tokenizer from the FP16 snapshot `aa8e7253…`; llama.cpp build `b12359-b1b770d90`. Scope decision: GGUF is only consumed as a user-supplied artifact, never produced here. PPL comes from the engine through ctypes; loadability and generation go through the OpenAI-compatible server.

```bash
.venv/bin/python -m ci.m5_gguf --gguf runs/m5-gguf/gguf/qwen2.5-3b-instruct-q4_k_m.gguf \
  --model-id Qwen/Qwen2.5-3B-Instruct-GGUF --revision 7dabda4d13d513e3e842b20f0d435c732f172cbe \
  --tokenizer-path <FP16 snapshot> --tokenizer-model-id Qwen/Qwen2.5-3B-Instruct \
  --tokenizer-revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --lib-dir runs/tools/llama-b12359/llama-b12359 \
  --baseline-db runs/m2-methods/crucible.db --baseline-run-id af278a399f003a9d90cfef24 \
  --base-model-id Qwen/Qwen2.5-3B-Instruct --device cpu|gpu --workdir runs/m5-gguf/<device>-3b
```

| Run | backend | PPL | Recovery vs FP16 11.1320 | Weights | Load | PPL time | Peak RSS | Generation |
|---|---|---|---|---|---|---|---|---|
| CPU (4 threads) | `gguf_llamacpp_cpu` | 11.7177 | **0.9500** | 1.96 GiB | 2.58 s | 298.1 s | 4.84 GiB | 5.08 tok/s, TTFT 1.96 s |
| GPU (all layers offloaded) | `gguf_llamacpp` | 11.6537 | **0.9552** | 1.96 GiB | 0.70 s | 23.16 s | 2.85 GiB | 76.63 tok/s, TTFT 0.039 s |

GGUF Q4_K_M runs on native llama.cpp kernels, so weights and peak memory do not mean the same thing as the dequantized HF footprint in M2. CPU and GPU efficiency stay in separate groups. The FP16 baseline and the GGUF run share the same HF tokenizer and window slicing, so the recovery numbers are comparable. The ctypes ABI is pinned to x86-64 build `b12359-b1b770d90`; revalidate when upgrading llama.cpp.

### Community comparison layer

`crucible-community-result/1` is an exchange format for external measurements: method, model with a pinned revision, protocol (dataset, config, pinned revision, split, windows), metrics and an artifact digest. Unknown keys are rejected; recovery is derived from `baseline_ppl` and PPL, never accepted from the submitter. The validator is pure stdlib and **never writes an L4 Run Record or the RunStore**.

```bash
python3 -m ci.community_results tests/fixtures/community_result.json
```

## Contribute a method

A method joins the pipeline through the unchanged `MethodAdapter` contract: `describe` returns a `MethodMeta`, `produce` returns a content-addressed `ArtifactRef`. Black-box adapters (a prebuilt artifact you cannot or do not want to produce here) never run `produce`.

The fastest path is one file:

1. Copy `ci/plugin_template/example_adapter.py`.
2. Rename `ExamplePluginAdapter`, `RECIPE` and `KIND`.
3. Add a smoke test (see `tests/test_plugin_template.py`).

```bash
python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke
```

The template's weights are synthetic and make no quality claim. It only proves a third-party method can run through all four stages without touching the L4 schema or the adapter contract.

### Publish a result for comparison

A community result is the minimal self-describing record for an external measurement, schema `crucible-community-result/1`:

- `method`: name, visibility (`whitebox` / `blackbox`), backend;
- `model`: id and a pinned revision;
- `protocol`: dataset, config, pinned revision, split, `seq_len`, `windows`;
- `metrics`: `ppl`, plus optional `weight_bytes`, `ttft_seconds`, `tokens_per_second`;
- `artifact`: sha256 and format (`json` / `safetensors` / `compressed-tensors` / `gguf`), optional `uri`;
- optional: `baseline_ppl`, `crucible` (`code_commit`, `run_id`, `config_hash`), `notes`.

Unknown keys are rejected. Recovery is derived from `ppl` and `baseline_ppl` and is never submitted.

```bash
python3 -m ci.community_results path/to/result.json
```

A validated result stays a plain dictionary. It is an exchange format for lining an external number up against a Crucible one; it is not a Run Record and is never written to the RunStore.

## M6 robustness and reproducibility (measured)

3B / W4A16 GPTQ g128, fixed model / recipe / protocol; only the seed (7 / 13 / 42) and the evaluation set (wikitext2 / wikitext103, same locked revision, 64x512 windows) vary. Seed takes effect by explicitly shuffling the calibration set before quantization; `shuffle_calibration_samples` stays `False` because turning it `True` makes llmcompressor 0.15 crash on float sampler indices (the failed Run is retained).

| Eval set | seed | FP16 baseline PPL | GPTQ PPL | Recovery | Quantize time |
|---|---|---|---|---|---|
| wikitext2 | 7 / 13 / 42 | 11.1320 | 11.6278 / 11.6200 / 11.6153 | 0.9574 / 0.9580 / 0.9584 | 323.6 / 352.2 / 382.7 s |
| wikitext103 | 7 / 13 / 42 | 11.1584 | 11.6752 / 11.6541 / 11.6283 | 0.9557 / 0.9575 / 0.9596 | 340.6 / 338.6 / 342.6 s |

The derived report (`python3 -m api.report --dispersion-root runs/m6 ...`, no L4 schema change, no write-back to `quality.recovery`) gives within-group ranges: wikitext2 PPL **0.0125** / recovery **0.0010**; wikitext103 PPL **0.0468** / recovery **0.0039**. FP16 baseline PPL is seed-insensitive, so dispersion comes from quantization. Absolute PPL across datasets is not comparable; M2's single 0.9432 is not directly comparable either because the protocol changed. Details: `docs/记录/数据源手册.md` §11.

## M7 per-layer sensitivity (measured)

The 3B GPTQ g128 artifact from M6 seed 7 was re-evaluated in a fresh process (no re-quantization). Evaluate run `7e03c6c47c05876c74cb0743` writes `metrics.diagnostic.layer_error` with 36 indexable layers.

| Item | Value |
|---|---|
| PPL | 11.627836 (bit-identical to M6 seed 7) |
| Metric | `relative_hidden_state_change`, same 64x512 windows, baseline-free proxy |
| Error range | 0.264659 - 19.305201 |
| Outliers | L1 19.305201 (embedding-to-decoder scale jump), L36 0.875582 |

The panel heatmap reads real values and drills down to the run; mock is only a fallback flagged with a warning. Protocol and evidence: `docs/记录/数据源手册.md` §12. FP16-reference per-layer reconstruction error remains uncollected (8 GiB cannot hold both 3B FP16 and the quantized model).

## M8 cloud 7B white-box evaluation (measured)

On an AutoDL RTX 4090 24 GiB with the same protocol (wikitext2 64x512, locked commit `a09a35458c702b33eeacc393d103063234e8bc28`, seed 7, `--gpu-memory 22GiB --cpu-memory 4GiB`), all white-box methods ran without CPU offload. Evidence: `runs/m8-cloud/`; 3B no-offload control: `runs/m8-3b-noload/`.

| Method | PPL | Recovery | Weights | Quantize time |
|---|---|---|---|---|
| FP16 baseline | 9.4815 | 1.0000 | 14.20 GiB | — |
| W4A16 RTN g128 | 10.2242 | 0.9274 | 5.18 GiB | 55.1 s |
| W4A16 GPTQ g128 | 9.9303 | 0.9548 | 5.18 GiB | 126.1 s |
| W4A16 AWQ g128 (ASYM) | 9.8973 | 0.9580 | 5.20 GiB | 270.3 s |
| W4A16 GPTQ g64 | 9.8714 | **0.9605** | 5.27 GiB | 126.4 s |

The M5 7B RTN OOM was a local 8 GiB limit; 24 GiB makes white-box methods runnable. 7B and 3B results are never mixed. Peak VRAM 14.6-14.9 GiB is the HF dequantized footprint, not a 4-bit kernel. Model download, install and sha256 checks ran in no-GPU mode; only measurements used the GPU (actual charge about 9 yuan). Run ids and protocol: `docs/记录/数据源手册.md` §13.

## Not covered

vLLM-specific kernels, GGUF quantization *production* (GGUF enters only as a user-supplied artifact), FP16-to-quantized per-layer reconstruction error (M7 / M8 provide baseline-free proxies; the panel no longer relies solely on mock). Later milestones are in `docs/状态.md`.

## Docs and license

- System spec: `docs/设计方案.md`
- Process, red lines, definition of done: `docs/执行手册.md`
- Current state: `docs/状态.md`
- Closeout report: [docs/记录/验收报告/结项总览.md](docs/记录/验收报告/结项总览.md)
- Contributing: `CONTRIBUTING.md`
- License: Apache-2.0 (see `LICENSE`)
