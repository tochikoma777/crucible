# Crucible

**A local-first bench for LLM quantization experiments.** It answers three questions about a quantization scheme: is it better than the baseline, why, and can someone else rerun it exactly?

> Project closed · Doc version v1.5 · code tag `v0.9.0` (M8 is the final code milestone) · Apache-2.0
> [中文](README.md) · This file translates the conclusions in the Chinese README; the Chinese version is authoritative.

[Why Crucible](#why-crucible) · [Five-minute start](#five-minute-start) · [Installation](#installation) · [Core concepts](#core-concepts) · [Measured evidence](#measured-evidence) · [Dashboard](#dashboard) · [Add a method](#add-a-method) · [Command reference](#command-reference) · [Boundaries](#boundaries) · [Docs](#docs)

---

## Why Crucible

The ecosystem does not lack quantization parts: llmcompressor runs quantization, lm-evaluation-harness scores models. What is missing is a pipeline that stitches **quantize → validate → evaluate → compare** into something auditable, reproducible and comparable across schemes — plus a lab notebook that remembers every detail.

Crucible fills that layer.

- **One experiment, fully recorded.** Every Run keeps its recipe, environment, calibration set, seed, metrics and artifact path. Failures and interruptions are kept too, not erased.
- **One ruler for every method.** FP16, RTN, GPTQ, AWQ and GGUF run under the same protocol; CPU and GPU efficiency stay in separate columns, never in the same chart.
- **Extension through contracts, not core edits.** A new method is one Python file + one recipe + one smoke test. White-box methods hand over code; black-box methods hand over artifacts only.
- **Charts that answer questions and lead back to evidence.** Four chart types derive from real Run Records; click a point to drill into that run's full lineage.
- **Runs locally, works offline.** One 8 GB GPU covers the full 3B pipeline; cloud 7B preparation runs in no-GPU mode, and only evaluation uses the GPU.

## Five-minute start

Python >= 3.10, CPU only, no third-party dependencies. From the repository root:

```bash
python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64
```

The command prints four Run Record JSON files and a compare view, and writes:

- `runs/smoke/artifacts/<sha256>.json`: content-addressed artifacts;
- `runs/smoke/crucible.db`: the SQLite RunStore.

This is a **wiring smoke test**. Weights come from a fixed-seed random generator rounded to 4 bit. It only proves the four stages run and records land in the store; it says nothing about any quantization scheme.

## Installation

Every module runs from the repository root as `python3 -m ...`; installing Crucible itself is unnecessary. `pyproject.toml` is reserved for future packaging; the install flow has not been verified.

| Scenario | Dependencies | Command |
|---|---|---|
| stdlib tests, CPU smoke | none | use system `python3` directly |
| Real quantization (3B / 7B) | `requirements-m1.txt` | `python3 -m venv .venv && .venv/bin/pip install -r requirements-m1.txt` |
| Dashboard server | `requirements-web.txt` | `.venv/bin/pip install -r requirements-web.txt` |
| Frontend tests | Node >= 18 | `cd web && npm install` |

GPU dependencies are pinned in `requirements-m1.txt` (torch 2.11.0+cu128, transformers 5.21.0, llmcompressor 0.15.0, compressed-tensors 0.20.1, datasets 5.2.0, accelerate 1.16.0, lm_eval 0.4.13). The cu128 wheel is verified only on sm_120 / RTX 5060 Laptop; a different GPU needs a matching wheel. Commands touching torch / transformers must use `.venv/bin/python`.

On this machine (WSL2), prefix network commands that download models or datasets with `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1`, otherwise HF Hub may time out or hit xet errors. This is a local network condition, not a general requirement.

## Core concepts

### The four-stage pipeline

```
quantize → validate → evaluate → compare
```

- Black-box methods (`prebuilt`, `gguf_llamacpp`) skip quantize and reference an existing artifact; validate / evaluate / compare never skip.
- A failed stage writes `status=failed`, an interrupted one `status=interrupted`. Records are never deleted.
- The same recipe in the same environment returns the same `ArtifactRef`; artifact paths and file names come from the sha256. A rerun is consistent in artifacts, not in run_id.

### Three contracts

Identifiers and field names are fixed in English from the first line of code.

- **`MethodAdapter`** (`methods/base.py`): white-box and black-box converge on one `produce` output; the evaluation layer does not distinguish algorithm sources. Artifact idempotence comes from content addressing.
- **`Recipe`**: a declarative recipe, a plain `dict` in code. Only `recipe_hash` / `config_hash` enter `Provenance`; the recipe body is not written back into the artifact.
- **`RunRecord`** (`core/records.py`): the only data source for the frontend. `quality` / `efficiency` / `diagnostic` metrics stay in separate groups and are never merged; the schema is closed and rejects unknown keys.

### Layout

| Directory | Role |
|---|---|
| `core/` | Run Record schema, canonical hash, SQLite RunStore |
| `methods/` | `MethodAdapter` contract; `RunContext` / `MethodMeta` / `ArtifactRef` |
| `backends/` | llmcompressor W4A16 (RTN / GPTQ / AWQ); prebuilt and GGUF black-box adapters |
| `runners/` | quantize → validate → evaluate → compare orchestration; directory artifacts, baseline recovery |
| `eval/` | PPL (wikitext2 / wikitext103) and generation-efficiency probe; isolated evaluation; llama.cpp engine (ctypes) |
| `registry/` | Model, calibration-set and artifact caches (CalibrationManifest since M1) |
| `env/` | Hardware probe and VRAM budget (placeholder; probing is inlined in `ci/`) |
| `api/` `web/` | FastAPI serving Run Record JSON and chart views; React + ECharts dashboard with drill-down |
| `ci/` | tiny smoke, M1 single method, M2 method matrix, M5 GGUF intake, community result validator |
| `tests/` | stdlib `unittest` tests |

L0–L6 layering and the "does not own" boundaries are in `docs/设计方案.md` §2 and §7.

## Measured evidence

All numbers below come from real Runs in `runs/*/crucible.db`; full protocols and run ids are in `docs/记录/数据源手册.md`. Three reading notes: PPL is lower-is-better, recovery is higher-is-better; **7B and 3B are different models, so recovery is never computed across them**; peak VRAM is the BF16 footprint **after** HF compressed-tensors dequantization, not the footprint of a 4-bit kernel.

### 3B: methods and protocol

Environment: RTX 5060 Laptop 8 GB (sm_120), WSL2, Python 3.13. Model: Qwen2.5-3B-Instruct pinned at commit `aa8e7253…`. Protocol: first 64 x 512 tokens of the wikitext2 test split; FP16 baseline goes through the black-box `prebuilt`.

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

RTN is a weak baseline with no error compensation; 0.725 is a negative result, not a statement about W4A16 in general. The artifact is about 3x rather than 4x smaller because `lm_head` and the embedding (tied, about 0.62 GB) stay in BF16, so Linear layers are about 4.125 bit/weight. Efficiency numbers are affected by CPU offload and use a different configuration from FP16; read them as order of magnitude only. Failed and interrupted runs are in `runs/m1-qwen3b/crucible.db`.

Same model and protocol (`max_memory={0:5GiB,cpu:8GiB}`, wikitext2 64 x 512), FP16 / RTN / GPTQ in one matrix — does 0.725 come from the method or the protocol?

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

GPTQ lifts recovery from 0.725 to 0.943 (g128) / 0.958 (g64): **M1's 0.725 is the floor of the RTN method, not a property of W4A16 or of the protocol.** TTFT and tok/s are noisy and are order of magnitude only.

A third white-box method, AWQ, was measured under the M2 protocol. In llmcompressor 0.15, AWQ is a two-step recipe, `transform.AWQModifier` + `QuantizationModifier(scheme="W4A16_ASYM")`, which differs in scheme from the symmetric W4A16 of RTN / GPTQ; state the scheme when comparing.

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

AWQ beats RTN's 0.725 but does not improve on GPTQ's 0.943 (g128) / 0.958 (g64). Quantization took about 35 min on the 8 GiB card. Report export contains a method x metric matrix and run lineage (recipe / config hash, environment digest, calibration set, seed, metrics, artifact paths); the frontend never reads raw SQLite tables.

### 7B: from 8 GB to 24 GB

Qwen2.5-7B-Instruct, pinned at `a09a35458c702b33eeacc393d103063234e8bc28`, under the same protocol (wikitext2 test, 64 x 512, HF tokenizer, isolated process). The 8 GiB card uses `max_memory={0:7GiB,cpu:9GiB}` with CPU offload, which differs from the 3B config (`{0:5GiB,cpu:8GiB}`), so compare only within 7B.

```bash
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m5-7b \
  --model-id Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --gpu-memory 7GiB --cpu-memory 9GiB --recipe-prefix qwen2.5-7b
```

| Method | PPL (64 x 512 = 32768 tokens) | Weights | Peak VRAM | Load | PPL time | Generation |
|---|---|---|---|---|---|---|
| FP16 baseline | **9.4774** | 14.20 GiB | 6.99 GiB | 85.3 s | 11780 s (3.27 h) | 0.012 tok/s, TTFT 133 s |

With CPU offload on an 8 GiB card one evaluation takes 3.3 hours and the generation probe is barely usable (tpot 77 s/token) — measured values, not a claim that the configuration is practical. The white-box RTN (g128) control quantized successfully (504.8 s, 5.56 GB artifact), but both evaluation attempts (in-process and isolated worker) hit CUDA OOM while `compressed-tensors` dequantizes the 7B model. There is therefore **no usable 7B white-box PPL / recovery (⚠️)**: what is missing is the evaluation, not the quantized artifact. Failed runs are in `runs/m5-7b/crucible.db`.

The same pinned model on an AutoDL RTX 4090 24 GiB, same protocol, seed 7, `--gpu-memory 22GiB --cpu-memory 4GiB`, no CPU offload. Evidence is in `runs/m8-cloud/`; the 3B no-offload control is in `runs/m8-3b-noload/`.

| Method | PPL | Recovery | Weights | Quantization time |
|---|---|---|---|---|
| FP16 baseline | 9.4815 | 1.0000 | 14.20 GiB | — |
| W4A16 RTN g128 | 10.2242 | 0.9274 | 5.18 GiB | 55.1 s |
| W4A16 GPTQ g128 | 9.9303 | 0.9548 | 5.18 GiB | 126.1 s |
| W4A16 AWQ g128 (ASYM) | 9.8973 | 0.9580 | 5.20 GiB | 270.3 s |
| W4A16 GPTQ g64 | 9.8714 | **0.9605** | 5.27 GiB | 126.4 s |

The M5 7B RTN ⚠️ OOM was a local 8 GiB limit; 24 GiB makes RTN / GPTQ / AWQ runnable. Peak VRAM 14.6-14.9 GiB is still the HF dequantized footprint, not a 4-bit kernel. Model download, install and sha256 checks ran in no-GPU mode; only measurements used the GPU (actual charge about 9 yuan). Protocol and run ids: `docs/记录/数据源手册.md` §13.

### GGUF: the CPU route

User-supplied `qwen2.5-3b-instruct-q4_k_m.gguf` (Qwen/Qwen2.5-3B-Instruct-GGUF, pinned at `7dabda4d13d513e3e842b20f0d435c732f172cbe`, sha256 `626b4a6678b8…`); tokenizer from the FP16 snapshot `aa8e7253…`; llama.cpp build `b12359-b1b770d90`. Boundary: **GGUF is consumed as a user-supplied artifact only, never produced here.** PPL comes from the engine through ctypes; loadability and generation go through the OpenAI-compatible server.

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

### Multiple seeds and a second dataset

3B / W4A16 GPTQ g128, fixed model / recipe / protocol; only the seed (7 / 13 / 42) and the evaluation set (wikitext2 / wikitext103, same pinned revision, 64 x 512 windows) vary — dispersion instead of a single number. Seed takes effect by explicitly shuffling the calibration set before quantization; `shuffle_calibration_samples` stays `False` because turning it `True` crashes llmcompressor 0.15 on float sampler indices (the failed Run is kept).

| Eval set | seed | FP16 baseline PPL | GPTQ PPL | Recovery | Quantize time |
|---|---|---|---|---|---|
| wikitext2 | 7 / 13 / 42 | 11.1320 | 11.6278 / 11.6200 / 11.6153 | 0.9574 / 0.9580 / 0.9584 | 323.6 / 352.2 / 382.7 s |
| wikitext103 | 7 / 13 / 42 | 11.1584 | 11.6752 / 11.6541 / 11.6283 | 0.9557 / 0.9575 / 0.9596 | 340.6 / 338.6 / 342.6 s |

The derived report (`python3 -m api.report --dispersion-root runs/m6 ...`, no L4 schema change, no write-back to `quality.recovery`) gives within-group ranges: wikitext2 PPL **0.0125** / recovery **0.0010**; wikitext103 PPL **0.0468** / recovery **0.0039**. FP16 baseline PPL is seed-insensitive, so dispersion comes from quantization. Absolute PPL across datasets is not comparable; M2's single 0.9432 is not directly comparable either because the protocol changed. Details: `docs/记录/数据源手册.md` §11.

### Per-layer diagnostics

The 3B GPTQ g128 artifact from M6 seed 7 was re-evaluated in a fresh process (no re-quantization). Evaluate run `7e03c6c47c05876c74cb0743` writes `metrics.diagnostic.layer_error` with 36 indexable layers.

| Item | Value |
|---|---|
| PPL | 11.627836 (bit-identical to M6 seed 7) |
| Metric | `relative_hidden_state_change`, same 64x512 windows, baseline-free proxy |
| Error range | 0.264659 - 19.305201 |
| Outliers | L1 19.305201 (embedding-to-decoder scale jump), L36 0.875582 |

The panel heatmap reads real values and drills down to the run; mock is only a fallback flagged with a warning. Protocol and evidence: `docs/记录/数据源手册.md` §12. FP16-reference per-layer reconstruction error remains uncollected (8 GiB cannot hold both 3B FP16 and the quantized model).

## Dashboard

The dashboard reads from `RunStore`: `api/` serves L4 Run Record JSON and chart views; `web/` renders four chart types with React + ECharts and drills down from a point. The frontend never opens SQLite directly.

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
- Contract: `recovery` is derived from real PPL by `eval/recovery.py`; `bits` is derived from `adapter_name`. Neither is a stored Run Record field and `api/` never writes them back to the schema.

Measured: API on the M2 store returned `/runs` 200 (11 records), `/charts` 200 (4 points), recovery `[1.0, 0.7250, 0.9432, 0.9575]`; real data rendered SVG successfully; `cd web && npm test` 7/7.

## Add a method

A contribution is one Python file implementing `MethodAdapter`, one recipe, and one smoke test. White-box methods implement `produce` to quantize; black-box methods return an existing artifact's `ArtifactRef`. The evaluation layer does not distinguish sources, and artifacts use content addressing.

The fastest path: copy `ci/plugin_template/example_adapter.py`, rename the adapter, RECIPE and KIND, and add a smoke test like `tests/test_plugin_template.py`. The template's weights are synthetic; it only proves a third-party method can run through all four stages without touching the L4 schema or the adapter contract — it makes no quality claim.

External results use `crucible-community-result/1`: method, model with a pinned revision, protocol (dataset, config, pinned revision, split, windows), metrics and an artifact digest. Unknown keys are rejected; recovery is derived from `baseline_ppl` and PPL, never accepted from the submitter. The validator is pure stdlib and **never writes an L4 Run Record or the RunStore**.

```bash
python3 -m ci.community_results tests/fixtures/community_result.json
```

## Command reference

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
| M6 multi-seed matrix | one workdir per seed, baseline -> gptq -> compare: `--seed 7/13/42 --shuffle-by-seed --workdir runs/m6/wikitext2-seed<N>` (opt-in; default off to preserve M0-M5 reproducibility) |
| M6 second dataset | add `--eval-dataset Salesforce/wikitext --eval-dataset-config wikitext-103-v1` (same locked revision, 64x512 windows) |
| Dispersion report | `python3 -m api.report --db runs/m6/wikitext2-seed7/crucible.db --out runs/m6/dispersion-report.md --dispersion-root runs/m6` |
| M7 per-layer re-evaluation | `.venv/bin/python -m ci.m2_methods --workdir runs/m6/wikitext2-seed7 --resume-state runs/m6/wikitext2-seed7/phase_quantize_gptq.json --seed 7 --shuffle-by-seed` (reuse the quantized artifact; validate + evaluate in a fresh process, writing `metrics.diagnostic.layer_error`) |
| M8 cloud 7B | `scripts/m8_cloud.sh env` / `run baseline\|rtn\|gptq\|awq\|compare` / `fetch`; credentials only from environment variables (`M8_HOST` / `M8_PORT` / `M8_USER` / `M8_KEY`); no-GPU mode with `M8_NO_GPU=1` installs dependencies only; GPU mode uses `HF_HUB_OFFLINE=1` with the offline cache |
| Dashboard dependencies | `.venv/bin/pip install -r requirements-web.txt`; `cd web && npm install` |
| Dashboard API | `.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000` |
| Frontend tests | `cd web && npm test` (Node >= 18) |
| View the dashboard | `cd web && python3 -m http.server 8080` -> `http://localhost:8080/index.html` |

## Boundaries

Quality conclusions hold only within the local 3B + wikitext2 measurements; M8's 7B is separate, and 7B and 3B are never mixed. CPU and GPU efficiency stay in separate columns, never in the same Pareto chart. A single result is not written up as a general conclusion.

The following are decided out of scope: vLLM-specific kernels, GGUF quantization *production* (GGUF enters only as a user-supplied artifact), FP16-to-quantized per-layer reconstruction error (M7 / M8 provide baseline-free proxies), and coverage collection. The FP16-reference per-layer ground truth remains uncollected (⚠️), and the M0 acceptance report was not archived (⚠️).

Later milestones and current progress are in `docs/状态.md`; the original plan's milestones are in `docs/设计方案.md` §10 (up to M5).

## Docs

- System spec: `docs/设计方案.md`
- Process, red lines, definition of done: `docs/执行手册.md`
- Current state: `docs/状态.md`
- Closeout report: [docs/记录/验收报告/结项总览.md](docs/记录/验收报告/结项总览.md)
- Measured data and sources: `docs/记录/数据源手册.md`
- Contributing: `CONTRIBUTING.md`
- License: Apache-2.0 (see `LICENSE`)
