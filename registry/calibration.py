"""Calibration manifests: fixed, hashable descriptions of a calibration set."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from core.hashing import sha256_canonical


@dataclass(frozen=True)
class CalibrationManifest:
    dataset: str
    config: str
    revision: str
    split: str
    samples: int
    seq_len: int
    seed: int

    @property
    def digest(self) -> str:
        return sha256_canonical(asdict(self))

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "digest": self.digest}

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return path
