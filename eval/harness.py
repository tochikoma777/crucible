"""Evaluation harness: wikitext PPL plus a small generation probe.

Heavy dependencies (torch / transformers / datasets) are imported lazily so the
stdlib-only unit tests keep running without the M1 virtualenv.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from core.records import Metrics
from methods.base import ArtifactRef, RunContext

WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
_LAYER_ERROR_METRIC = "relative_hidden_state_change"


def _layer_error_sums(hidden_states: Any) -> tuple[list[float], int]:
    """Per-layer sums of ||h_l - h_{l-1}|| / ||h_{l-1}|| over the window tokens."""
    import torch

    states = list(hidden_states)
    if len(states) < 2:
        return [], 0
    sums: list[float] = []
    token_count = 0
    for previous, current in zip(states, states[1:]):
        prev = previous[:, :-1, :].float()
        cur = current[:, :-1, :].float()
        if cur.device != prev.device:
            cur = cur.to(prev.device)
        delta_norm = torch.linalg.vector_norm(cur - prev, dim=-1)
        base_norm = torch.linalg.vector_norm(prev, dim=-1).clamp_min(1e-6)
        per_token = delta_norm / base_norm
        sums.append(float(per_token.sum().item()))
        token_count = int(per_token.numel())
    return sums, token_count


def build_layer_error(
    sums: list[float], token_count: int, windows: int
) -> dict[str, Any] | None:
    """Aggregate per-layer sums into the diagnostic payload (stdlib-only)."""
    if not sums or token_count == 0:
        return None
    return {
        "metric": _LAYER_ERROR_METRIC,
        "aggregation": "mean_over_tokens_then_windows",
        "baseline_free": True,
        "windows": windows,
        "tokens": token_count,
        "layers": [
            {"layer": index, "error": round(value / token_count, 6)}
            for index, value in enumerate(sums, start=1)
        ],
        "note": (
            "sensitivity proxy: relative hidden-state change per decoder layer, "
            "not FP16 reconstruction error"
        ),
    }


class PerplexityEvaluator:
    """Load an artifact, measure wikitext PPL, then probe decode speed."""

    def __init__(
        self,
        *,
        dataset: str = "Salesforce/wikitext",
        config: str = "wikitext-2-raw-v1",
        revision: str = WIKITEXT_REVISION,
        split: str = "test",
        seq_len: int = 512,
        max_windows: int = 64,
        max_new_tokens: int = 16,
        device: str = "cuda:0",
        max_memory: dict[int | str, str] | None = None,
        isolated: bool = False,
    ) -> None:
        self.dataset = dataset
        self.config = config
        self.revision = revision
        self.split = split
        self.seq_len = seq_len
        self.max_windows = max_windows
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.max_memory = max_memory
        self.isolated = isolated

    def _load_dataset_text(self) -> str:
        from datasets import load_dataset

        data = load_dataset(
            self.dataset,
            self.config,
            split=self.split,
            revision=self.revision,
        )
        return "\n\n".join(text for text in data["text"] if text.strip())

    def evaluate(self, artifact: ArtifactRef, ctx: RunContext) -> Metrics:
        if self.isolated:
            return self._evaluate_isolated(artifact)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = artifact.path
        if not path.is_dir():
            raise ValueError("evaluator requires a directory artifact")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        load_started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForCausalLM.from_pretrained(
            str(path),
            dtype="auto",
            device_map=self.device,
            max_memory=self.max_memory,
            low_cpu_mem_usage=True,
        )
        model.eval()
        load_seconds = time.perf_counter() - load_started

        text = self._load_dataset_text()
        encoded = tokenizer(text, return_tensors="pt").input_ids[0]
        nll_sum = 0.0
        token_count = 0
        windows = 0
        layer_sums: list[float] | None = None
        layer_tokens = 0
        ppl_started = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, self.max_windows * self.seq_len, self.seq_len):
                window = encoded[start : start + self.seq_len + 1]
                if window.numel() < 2:
                    break
                ids = window.unsqueeze(0).to(model.device)
                outputs = model(input_ids=ids, output_hidden_states=True)
                logits = outputs.logits[:, :-1, :]
                labels = ids[:, 1:]
                hidden_states = getattr(outputs, "hidden_states", None)
                if hidden_states:
                    window_sums, window_tokens = _layer_error_sums(hidden_states)
                    if window_sums:
                        if layer_sums is None:
                            layer_sums = [0.0] * len(window_sums)
                        for index, value in enumerate(window_sums):
                            layer_sums[index] += value
                        layer_tokens += window_tokens
                window_nll = 0.0
                for offset in range(0, logits.size(1), 128):
                    chunk = logits[:, offset : offset + 128, :].float()
                    chunk_labels = labels[:, offset : offset + 128]
                    window_nll += float(
                        torch.nn.functional.cross_entropy(
                            chunk.reshape(-1, chunk.size(-1)),
                            chunk_labels.reshape(-1),
                            reduction="sum",
                        ).item()
                    )
                    del chunk, chunk_labels
                nll_sum += window_nll
                token_count += int(labels.numel())
                windows += 1
                del outputs, logits, labels
                if windows % 8 == 0:
                    torch.cuda.empty_cache()
        ppl_seconds = time.perf_counter() - ppl_started
        if token_count == 0:
            raise ValueError("calibration text produced no tokens")

        quality: dict[str, Any] = {
            "ppl": math.exp(nll_sum / token_count),
            "ppl_tokens": token_count,
            "ppl_windows": windows,
        }
        efficiency: dict[str, Any] = {
            "load_seconds": round(load_seconds, 3),
            "ppl_seconds": round(ppl_seconds, 3),
        }
        diagnostic: dict[str, Any] = {
            "eval": {
                "dataset": self.dataset,
                "config": self.config,
                "revision": self.revision,
                "split": self.split,
                "seq_len": self.seq_len,
                "max_windows": self.max_windows,
                "device": str(model.device),
                "device_map": self.device,
                "max_memory": (
                    {str(key): value for key, value in self.max_memory.items()}
                    if self.max_memory
                    else None
                ),
                "loader": "transformers+compressed-tensors",
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
            }
        }
        layer_error = build_layer_error(layer_sums or [], layer_tokens, windows)
        if layer_error is not None:
            diagnostic["layer_error"] = layer_error
        quant_config = getattr(model.config, "quantization_config", None)
        if quant_config is not None:
            if hasattr(quant_config, "to_dict"):
                quant_config = quant_config.to_dict()
            diagnostic["eval"]["quantization_config"] = {
                "quant_method": quant_config.get("quant_method"),
                "format": quant_config.get("format"),
                "ignore": quant_config.get("ignore"),
            }

        try:
            efficiency.update(self._generation_probe(model, tokenizer))
        except Exception as exc:  # generation is optional; PPL is the contract
            torch.cuda.empty_cache()
            diagnostic["generation_error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
        efficiency["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
        return Metrics(quality=quality, efficiency=efficiency, diagnostic=diagnostic)

    def _evaluate_isolated(self, artifact: ArtifactRef) -> Metrics:
        """Run the evaluator in a fresh process to drop quantization VRAM."""
        command = [
            sys.executable,
            "-m",
            "eval.worker",
            "--artifact-uri",
            artifact.uri,
            "--dataset",
            self.dataset,
            "--dataset-config",
            self.config,
            "--dataset-revision",
            self.revision,
            "--dataset-split",
            self.split,
            "--seq-len",
            str(self.seq_len),
            "--max-windows",
            str(self.max_windows),
            "--max-new-tokens",
            str(self.max_new_tokens),
            "--device",
            self.device,
        ]
        if self.max_memory:
            command.extend(
                [
                    "--max-memory",
                    json.dumps(
                        {str(key): value for key, value in self.max_memory.items()}
                    ),
                ]
            )
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            tail = "\n".join(result.stderr.strip().splitlines()[-12:])
            raise RuntimeError(f"isolated evaluator failed:\n{tail}")
        payload = None
        for line in result.stdout.splitlines():
            if line.startswith("@@METRICS@@"):
                payload = json.loads(line[len("@@METRICS@@") :])
                break
        if payload is None:
            raise RuntimeError("isolated evaluator produced no metrics marker")
        return Metrics(
            quality=payload["quality"],
            efficiency=payload["efficiency"],
            diagnostic=payload["diagnostic"],
        )

    def _generation_probe(self, model: Any, tokenizer: Any) -> dict[str, Any]:
        import torch

        prompt = "The capital of France is"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = model(**inputs, use_cache=True)
            token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            past = output.past_key_values
            torch.cuda.synchronize()
            first_token_at = time.perf_counter()
            generated = [int(token.item())]
            for _ in range(self.max_new_tokens - 1):
                output = model(
                    input_ids=token,
                    past_key_values=past,
                    use_cache=True,
                )
                token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                past = output.past_key_values
                generated.append(int(token.item()))
            torch.cuda.synchronize()
            finished = time.perf_counter()
        elapsed = finished - started
        return {
            "ttft_seconds": round(first_token_at - started, 6),
            "tpot_seconds": round(
                (finished - first_token_at) / max(len(generated) - 1, 1), 6
            ),
            "tokens_per_second": round(len(generated) / elapsed, 3),
            "generated_tokens": len(generated),
            "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
        }
