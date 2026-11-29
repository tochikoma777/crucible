# Crucible

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Tag](https://img.shields.io/badge/tag-v0.9.0-green)

A local-first bench for LLM quantization experiments.

Quantize, validate, evaluate and compare run in one pipeline. Each run records its recipe, environment, metrics and artifact path in a Run Record; failed runs are kept too.

**M9 closed** (`v0.9.0`); the M10 UI pass is merged, targeting tag `v0.10.0`. [中文](README.md)

```mermaid
flowchart LR
    W["White box: RTN / GPTQ / AWQ (W4A16)"] --> P["quantize → validate → evaluate → compare"]
    B["Black box: FP16 baseline / GGUF (llama.cpp)"] -. skips quantize .-> P
    P --> R[("Run Record / crucible.db")]
    R --> U["Dashboard: Pareto / bitwidth / layers / lineage"]
```

## Highlights

- Four schemes share one protocol: RTN, GPTQ, AWQ (W4A16), and the FP16 black-box baseline.
- White-box and black-box methods share one protocol; GGUF artifacts enter through llama.cpp, never produced here.
- Multiple seeds and a second dataset measure dispersion; per-layer error shows where accuracy drops.
- A React + ECharts dashboard with four charts, each drilling back to its run.
- Adding a method means one Python file + one recipe + one smoke test.

## Five-minute start

Python 3.10+, CPU only, no third-party dependencies:

```bash
python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64
```

It prints four Run Records and a compare view, and writes `runs/smoke/crucible.db`. Weights are fixed-seed random values rounded to 4 bit, so this only proves the four stages run; it says nothing about any quantization scheme.

## Real quantization

Requires Python 3.13 + CUDA 12.8 wheels (pinned in `requirements-m1.txt`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-m1.txt
.venv/bin/python -m ci.m2_methods --method baseline --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method rtn      --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method gptq     --workdir runs/m2-methods
.venv/bin/python -m ci.m2_methods --method compare  --workdir runs/m2-methods
```

> On this machine (WSL2), prefix download commands with `HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1`. A different GPU needs a matching cu128 wheel.

## Measured results

PPL is lower-is-better, recovery is higher-is-better. Recovery is always relative to the same model's FP16 baseline; models are never compared across sizes. Peak VRAM is the BF16 footprint after HF dequantization, not a 4-bit kernel.

**3B · Qwen2.5-3B-Instruct · wikitext2 64x512 · 8 GiB GPU**

| Method                  |     PPL | Recovery | Weights   | Quant. time |
|-------------------------|---------|----------|-----------|-------------|
| FP16 baseline           | 11.1320 | 1.0000   | 5.76 GiB  | —           |
| W4A16 RTN (g128)        | 15.3553 | 0.7250   | 1.92 GiB  | 136 s       |
| W4A16 GPTQ (g128)       | 11.8024 | 0.9432   | 1.92 GiB  | 349 s       |
| W4A16 GPTQ (g64)        | 11.6266 | 0.9575   | 1.96 GiB  | 365 s       |
| W4A16 AWQ (g128, ASYM)  | 12.0755 | 0.9219   | 1.93 GiB  | 2091.7 s    |

**7B · Qwen2.5-7B-Instruct · same protocol · 24 GiB cloud GPU**

| Method                  |     PPL | Recovery | Weights   | Quant. time |
|-------------------------|---------|----------|-----------|-------------|
| FP16 baseline           |  9.4815 | 1.0000   | 14.20 GiB | —           |
| W4A16 RTN (g128)        | 10.2242 | 0.9274   | 5.18 GiB  | 55.1 s      |
| W4A16 GPTQ (g128)       |  9.9303 | 0.9548   | 5.18 GiB  | 126.1 s     |
| W4A16 GPTQ (g64)        |  9.8714 | 0.9605   | 5.27 GiB  | 126.4 s     |
| W4A16 AWQ (g128, ASYM)  |  9.8973 | 0.9580   | 5.20 GiB  | 270.3 s     |

Reading the tables:

- RTN has no error compensation; 0.725 on 3B is RTN's floor, not a statement about W4A16. Under the same protocol GPTQ raises it to 0.943 / 0.958.
- AWQ uses `scheme="W4A16_ASYM"`, which differs in scheme from the symmetric W4A16 of RTN / GPTQ.
- On the local 8 GiB card, 7B FP16 needs CPU offload and one evaluation takes 3.3 hours; RTN quantized successfully but hit OOM at evaluation, so there is no usable local 7B white-box PPL. All methods run on 24 GiB (about 9 yuan; no-GPU mode only downloaded and checked, GPU mode only evaluated).

**GGUF · 3B · Q4_K_M**

| Run | backend             |     PPL | Recovery | Weights  |
|-----|---------------------|---------|----------|----------|
| CPU | `gguf_llamacpp_cpu` | 11.7177 | 0.9500   | 1.96 GiB |
| GPU | `gguf_llamacpp`     | 11.6537 | 0.9552   | 1.96 GiB |

Only user-supplied GGUF artifacts are consumed; GGUF is never produced here. PPL calls the llama.cpp library directly; the ctypes ABI is pinned to build `b12359-b1b770d90` and must be revalidated on upgrade.

Across seeds 7 / 13 / 42 and wikitext103, within-group ranges are wikitext2 PPL 0.0125 / recovery 0.0010, wikitext103 PPL 0.0468 / recovery 0.0039. Per-layer diagnostics write `metrics.diagnostic.layer_error`, 36 layers, range 0.264659–19.305201, run `7e03c6c47c05876c74cb0743`. Protocols and all run ids: `docs/记录/数据源手册.md`.

## Dashboard

```bash
.venv/bin/pip install -r requirements-web.txt
cd web && npm install
.venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
# second terminal
cd web && python3 -m http.server 8080
```

`GET /runs`, `GET /runs/{run_id}`, `GET /charts`; select a store with `CRUCIBLE_DB=<db>`, default `runs/m2-methods/crucible.db`. Four charts: Pareto, bitwidth, per-layer sensitivity, run lineage. The frontend only reads the JSON from `api/contract.py`, never raw SQLite tables.

![Crucible dashboard: filters, Pareto, bitwidth, and per-layer sensitivity heatmap](docs/记录/验收报告/assets/panel-m10.png)

The dashboard filters by stage / status, caps the number of runs, searches run_id / model / adapter, and sorts by time or recovery. Clicking a point or list entry drills into the run lineage. Pareto weights are shown in GiB, bitwidth is grouped by bit, and per-layer sensitivity uses a line for one adapter or a 5%–95% quantile heatmap for several. The layout collapses to one column on narrow screens; light/dark themes and current-view JSON export are available (Markdown reports still use `api/report.py`).

Clicking any data point drills down to that run's full lineage (recipe, environment, calibration set, seed, metrics, artifact paths). The fourth chart, run lineage, is a detail panel; a chart point or list entry switches it to that run.

## Add a method

Copy `ci/plugin_template/example_adapter.py`, rename the adapter, RECIPE and KIND, and add a smoke test. External results use `crucible-community-result/1`; the validator is pure stdlib and never writes the RunStore.

## Command reference

| Goal             | Command                                                                                                |
|------------------|--------------------------------------------------------------------------------------------------------|
| Smoke            | `python3 -m ci.tiny_model --workdir runs/smoke`                                                         |
| All tests        | `python3 -m unittest discover -s tests -t . -v`                                                         |
| One test         | `python3 -m unittest tests.test_pipeline.PipelineTest.test_rerun_is_idempotent_for_the_artifact -v`     |
| Count records    | `python3 -c "from core.store import RunStore; print(RunStore('runs/smoke/crucible.db').count())"`       |
| M1 end to end    | `.venv/bin/python -m ci.m1_qwen_w4a16 --workdir runs/m1-qwen3b --quantize-only`                         |
| M2 matrix        | `--method baseline` -> `rtn` -> `gptq` -> `compare` (`ci/m2_methods.py`, `--group-size 64/128`)         |
| M4 AWQ           | same workdir, `--method baseline` -> `awq` -> `compare`                                                |
| Plugin smoke     | `python3 -m ci.plugin_template.example_adapter --workdir runs/plugin-smoke`                             |
| Recovery gate    | `python3 -m ci.recovery_gate --matrix tests/fixtures/recovery_matrix.json`                              |
| Report export    | `python3 -m api.report --db runs/m4-awq/crucible.db --out runs/m4-awq/report.md`                        |
| M6 multi-seed    | one workdir per seed, `--seed 7/13/42 --shuffle-by-seed`, baseline -> gptq -> compare                  |
| M6 second data   | add `--eval-dataset Salesforce/wikitext --eval-dataset-config wikitext-103-v1`                          |
| Dispersion       | `python3 -m api.report --db runs/m6/wikitext2-seed7/crucible.db --out runs/m6/dispersion-report.md --dispersion-root runs/m6` |
| M7 per-layer     | `.venv/bin/python -m ci.m2_methods --workdir runs/m6/wikitext2-seed7 --resume-state runs/m6/wikitext2-seed7/phase_quantize_gptq.json --seed 7 --shuffle-by-seed` |
| M8 cloud 7B      | `scripts/m8_cloud.sh env` / `run <method>` / `fetch`; credentials from `M8_HOST` / `M8_PORT` / `M8_USER` / `M8_KEY` |
| Frontend tests   | `cd web && npm test`                                                                                   |

## Boundaries

- 3B and 7B are never mixed; recovery is relative to each model's FP16 baseline.
- CPU and GPU efficiency stay in separate columns, never in one Pareto chart; a single result is not a general conclusion.
- Decided out of scope: vLLM kernels, GGUF quantization production, FP16-reference per-layer reconstruction error, coverage collection; the M0 acceptance report was not archived.
- The dashboard is read-only and cannot edit Run Records; Markdown reports still come from `api/report.py`, while the UI exports the current view as JSON.

## Docs

| Doc                                      | Purpose                       |
|------------------------------------------|-------------------------------|
| `docs/设计方案.md`                       | System spec                   |
| `docs/执行手册.md`                       | Process, red lines, DoD       |
| `docs/记录/数据源手册.md`                | All measured numbers, run ids |
| `docs/状态.md`                           | Current state                 |
| `docs/记录/验收报告/结项总览.md`         | Closeout report               |
| `CONTRIBUTING.md`                        | Contributing                  |

## License

Apache-2.0, see `LICENSE`.
