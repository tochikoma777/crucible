"""Isolated evaluation worker: prints one Metrics JSON line to stdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.harness import PerplexityEvaluator
from methods.base import ArtifactRef

MARKER = "@@METRICS@@"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-uri", required=True)
    parser.add_argument("--dataset", default="Salesforce/wikitext")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    parser.add_argument("--dataset-revision", default="b08601e04326c79dfdd32d625aee71d232d685c3")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-windows", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-memory", default=None)
    args = parser.parse_args()

    path = Path(args.artifact_uri[len("file://") :])
    max_memory = json.loads(args.max_memory) if args.max_memory else None
    max_memory = (
        {
            (int(key) if key.isdigit() else key): value
            for key, value in max_memory.items()
        }
        if max_memory
        else None
    )
    ref = ArtifactRef(
        uri=args.artifact_uri,
        format="compressed-tensors",
        sha256=path.name if len(path.name) == 64 else "0" * 64,
        size_bytes=0,
        produced_by="isolated-evaluator",
        visibility="whitebox",
        kind="directory",
    )
    metrics = PerplexityEvaluator(
        dataset=args.dataset,
        config=args.dataset_config,
        revision=args.dataset_revision,
        split=args.dataset_split,
        seq_len=args.seq_len,
        max_windows=args.max_windows,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        max_memory=max_memory,
        isolated=False,
    ).evaluate(ref, None)
    print(MARKER + json.dumps(metrics.to_dict(), sort_keys=True))


if __name__ == "__main__":
    main()
