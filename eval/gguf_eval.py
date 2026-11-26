"""Evaluator for GGUF artifacts: PPL through the llama.cpp engine, plus a
generation probe through the OpenAI-compatible server.

The PPL job always runs in :mod:`eval.gguf_worker` (fresh process, clean peak
RSS). The generation probe reuses a server the caller already started for the
validate stage.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Any

from backends.gguf_llamacpp import LlamaCppServer, library_path_env
from core.records import Metrics
from methods.base import ArtifactRef, RunContext

MARKER = "@@METRICS@@"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


class GgufPerplexityEvaluator:
    def __init__(
        self,
        *,
        tokenizer_path: str,
        lib_dir: str,
        build: str = "unknown",
        dataset: str = "Salesforce/wikitext",
        config: str = "wikitext-2-raw-v1",
        revision: str = WIKITEXT_REVISION,
        split: str = "test",
        seq_len: int = 512,
        max_windows: int = 64,
        max_new_tokens: int = 16,
        n_gpu_layers: int = 0,
        threads: int = 4,
        server: LlamaCppServer | None = None,
        probe_prompt: str = "The capital of France is",
    ) -> None:
        self.tokenizer_path = tokenizer_path
        self.lib_dir = lib_dir
        self.build = build
        self.dataset = dataset
        self.config = config
        self.revision = revision
        self.split = split
        self.seq_len = seq_len
        self.max_windows = max_windows
        self.max_new_tokens = max_new_tokens
        self.n_gpu_layers = n_gpu_layers
        self.threads = threads
        self.server = server
        self.probe_prompt = probe_prompt

    def _score(self, artifact: ArtifactRef) -> dict[str, Any]:
        command = [
            sys.executable, "-m", "eval.gguf_worker",
            "--gguf-uri", artifact.uri,
            "--tokenizer-path", self.tokenizer_path,
            "--lib-dir", self.lib_dir,
            "--build", self.build,
            "--seq-len", str(self.seq_len),
            "--max-windows", str(self.max_windows),
            "--n-gpu-layers", str(self.n_gpu_layers),
            "--threads", str(self.threads),
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, check=False,
            env=library_path_env(self.lib_dir),
        )
        if result.returncode != 0:
            tail = "\n".join(result.stderr.strip().splitlines()[-12:])
            raise RuntimeError(f"gguf scoring worker failed:\n{tail}")
        for line in result.stdout.splitlines():
            if line.startswith(MARKER):
                return json.loads(line[len(MARKER) :])
        raise RuntimeError("gguf scoring worker produced no metrics marker")

    def evaluate(self, artifact: ArtifactRef, ctx: RunContext) -> Metrics:
        if self.server is not None and self.build == "unknown":
            # The validate stage already loaded the model; reuse its build label.
            self.build = self.server.build_info or "unknown"
        scored = self._score(artifact)
        metrics = Metrics(
            quality=scored["quality"],
            efficiency=scored["efficiency"],
            diagnostic=scored["diagnostic"],
        )
        if self.server is not None:
            started = time.perf_counter()
            try:
                probe = self.server.complete_stream(
                    self.probe_prompt, max_tokens=self.max_new_tokens
                )
            except Exception as exc:  # generation is optional; PPL is the contract
                metrics.diagnostic["generation_error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc)[:2000],
                }
            else:
                server_timings = probe.pop("server_timings", None)
                metrics.efficiency.update(probe)
                metrics.efficiency["probe_seconds"] = round(
                    time.perf_counter() - started, 3
                )
                metrics.diagnostic["generation_probe"] = {
                    "transport": "llama-server /v1/completions (stream)",
                    "timing_source": "client-measured; includes HTTP overhead",
                    "prompt": self.probe_prompt,
                    "server_timings": server_timings,
                    "prompt_cache_hit_tokens": (server_timings or {}).get("cache_n"),
                }
        return metrics
