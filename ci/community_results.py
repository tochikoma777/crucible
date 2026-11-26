"""Community result schema (L6, stdlib only).

A community result is the minimal, self-describing record an outside
contributor publishes for a quantized artifact. It lets a reader line an
external number up against a Crucible measurement; it is an exchange format,
not a Run Record. Nothing here writes to :class:`RunStore` or feeds the L4
schema: validated results stay plain dictionaries.

    python3 -m ci.community_results path/to/result.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from core.errors import SchemaError
from core.records import FLOATING_REVISIONS

SCHEMA_ID = "crucible-community-result/1"
KNOWN_ARTIFACT_FORMATS = frozenset(
    {"json", "safetensors", "compressed-tensors", "gguf"}
)
VISIBILITIES = ("whitebox", "blackbox")
PROTOCOL_FIELDS = (
    "dataset",
    "config",
    "revision",
    "split",
    "seq_len",
    "windows",
)
_TOP_LEVEL = frozenset(
    {
        "schema",
        "method",
        "model",
        "protocol",
        "metrics",
        "artifact",
        "baseline_ppl",
        "crucible",
        "notes",
    }
)


class CommunityResultError(SchemaError):
    """A community result does not satisfy the exchange schema."""


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CommunityResultError(f"{name} must be an object")
    return value


def _text(container: dict[str, Any], key: str, label: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CommunityResultError(f"{label} must be a non-empty string")
    return value


def _keys(container: dict[str, Any], name: str, allowed: frozenset[str]) -> None:
    unknown = sorted(set(container) - allowed)
    if unknown:
        raise CommunityResultError(f"{name} has unknown keys: {unknown}")


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CommunityResultError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise CommunityResultError(f"{name} must be finite")
    return number


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CommunityResultError(f"{name} must be a positive int")
    return value


def validate_result(payload: Any) -> dict[str, Any]:
    """Validate a community result and return it unchanged.

    Raises :class:`CommunityResultError` on the first problem. The returned
    object is the caller's own data; nothing is normalized or stored.
    """
    data = _object(payload, "result")
    _keys(data, "result", _TOP_LEVEL)
    if data.get("schema") != SCHEMA_ID:
        raise CommunityResultError(f"schema must be {SCHEMA_ID!r}")

    method = _object(data.get("method"), "method")
    _keys(method, "method", frozenset({"name", "visibility", "backend"}))
    _text(method, "name", "method.name")
    if method.get("visibility") not in VISIBILITIES:
        raise CommunityResultError(
            f"method.visibility must be one of {VISIBILITIES}"
        )
    _text(method, "backend", "method.backend")

    model = _object(data.get("model"), "model")
    _keys(model, "model", frozenset({"id", "revision"}))
    _text(model, "id", "model.id")
    revision = _text(model, "revision", "model.revision")
    if revision.strip().lower() in FLOATING_REVISIONS:
        raise CommunityResultError(
            "model.revision must pin a commit, not a floating ref"
        )

    protocol = _object(data.get("protocol"), "protocol")
    _keys(protocol, "protocol", frozenset(PROTOCOL_FIELDS) | {"device"})
    _text(protocol, "dataset", "protocol.dataset")
    _text(protocol, "config", "protocol.config")
    if _text(protocol, "revision", "protocol.revision").strip().lower() in FLOATING_REVISIONS:
        raise CommunityResultError(
            "protocol.revision must pin a commit, not a floating ref"
        )
    _text(protocol, "split", "protocol.split")
    _positive_int(protocol.get("seq_len"), "protocol.seq_len")
    _positive_int(protocol.get("windows"), "protocol.windows")

    metrics = _object(data.get("metrics"), "metrics")
    _keys(
        metrics,
        "metrics",
        frozenset({"ppl", "weight_bytes", "ttft_seconds", "tokens_per_second"}),
    )
    if _number(metrics.get("ppl"), "metrics.ppl") <= 0:
        raise CommunityResultError("metrics.ppl must be > 0")
    for key in ("weight_bytes", "ttft_seconds", "tokens_per_second"):
        if key in metrics:
            number = _number(metrics[key], f"metrics.{key}")
            if number < 0:
                raise CommunityResultError(f"metrics.{key} must be >= 0")

    artifact = _object(data.get("artifact"), "artifact")
    _keys(artifact, "artifact", frozenset({"sha256", "format", "uri"}))
    sha256 = _text(artifact, "sha256", "artifact.sha256")
    if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise CommunityResultError("artifact.sha256 must be a hex sha256")
    if artifact.get("format") not in KNOWN_ARTIFACT_FORMATS:
        raise CommunityResultError(
            f"artifact.format must be one of {sorted(KNOWN_ARTIFACT_FORMATS)}"
        )
    if "uri" in artifact:
        _text(artifact, "uri", "artifact.uri")

    if "baseline_ppl" in data and data["baseline_ppl"] is not None:
        if _number(data["baseline_ppl"], "baseline_ppl") <= 0:
            raise CommunityResultError("baseline_ppl must be > 0")

    if "crucible" in data and data["crucible"] is not None:
        crucible = _object(data["crucible"], "crucible")
        _keys(crucible, "crucible", frozenset({"code_commit", "run_id", "config_hash"}))
        for key in ("code_commit", "run_id", "config_hash"):
            if key in crucible:
                _text(crucible, key, f"crucible.{key}")

    if "notes" in data and data["notes"] is not None:
        _text(data, "notes", "notes")

    return data


def recovery_ppl(result: dict[str, Any]) -> float | None:
    """Baseline PPL over candidate PPL; None when the result names no baseline.

    Recovery is always derived here, never taken from the submitter.
    """
    baseline = result.get("baseline_ppl")
    if baseline is None:
        return None
    return float(baseline) / float(result["metrics"]["ppl"])


def protocol_mismatches(result: dict[str, Any], other: dict[str, Any]) -> list[str]:
    """Protocol fields on which two results disagree; empty means comparable."""
    left, right = result["protocol"], other["protocol"]
    return [
        key for key in PROTOCOL_FIELDS if left.get(key) != right.get(key)
    ]


def load_result(path: str) -> dict[str, Any]:
    try:
        text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
        payload = json.loads(text)
    except (OSError, json.JSONDecodeError) as exc:
        raise CommunityResultError(f"cannot read community result {path}: {exc}") from exc
    return validate_result(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Crucible community result")
    parser.add_argument("result", help="community result JSON (\"-\" for stdin)")
    args = parser.parse_args()

    try:
        result = load_result(args.result)
    except CommunityResultError as exc:
        print(f"[community] FAIL {args.result}: {exc}", file=sys.stderr)
        raise SystemExit(1)
    recovery = recovery_ppl(result)
    recovery_text = "n/a (no baseline_ppl)" if recovery is None else f"{recovery:.4f}"
    print(
        f"[community] OK {args.result} method={result['method']['name']} "
        f"model={result['model']['id']} ppl={result['metrics']['ppl']} recovery_ppl={recovery_text}"
    )


if __name__ == "__main__":
    main()
