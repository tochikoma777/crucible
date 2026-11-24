"""Canonical hashing helpers: recipe/config hashes, file digests, env digest."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Any

# Fields that identify one execution rather than the experiment definition.
# They must not influence config_hash / recipe_hash, otherwise the same
# recipe rerun into a new directory would look like a different experiment.
VOLATILE_KEYS = frozenset(
    {
        "dir",
        "output_dir",
        "run_id",
        "parent_run_id",
        "created_at",
        "started_at",
        "finished_at",
        "artifact_uri",
        "artifact_sha256",
        "size_bytes",
    }
)


def canonical_json(value: Any) -> str:
    """Serialize deterministically: sorted keys, no whitespace, UTF-8 kept."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_canonical(value: Any) -> str:
    return sha256_text(canonical_json(value))


def tree_files(root: str | os.PathLike[str]) -> list[Path]:
    """Files under ``root`` in deterministic relative-path order.

    Symlinks are followed (HF snapshots are symlink farms); broken links are
    skipped rather than raising. Cache metadata (``.cache`` / ``.git``) is not
    part of the artifact content.
    """
    base = Path(root)
    ignored = {".cache", ".git"}
    files = [
        path
        for path in base.rglob("*")
        if path.is_file()
        and (not path.is_symlink() or path.exists())
        and not ignored.intersection(path.relative_to(base).parts)
    ]
    return sorted(files, key=lambda path: path.relative_to(base).as_posix())


def sha256_tree(root: str | os.PathLike[str]) -> str:
    """Digest a directory as relative path + size + file digest per file."""
    base = Path(root)
    digest = hashlib.sha256()
    for path in tree_files(base):
        relative = path.relative_to(base).as_posix()
        stat = path.stat()
        digest.update(
            f"{relative}\0{stat.st_size}\0{sha256_file(path)}\n".encode("utf-8")
        )
    return digest.hexdigest()


def tree_size(root: str | os.PathLike[str]) -> int:
    return sum(path.stat().st_size for path in tree_files(root))


def strip_volatile(value: Any) -> Any:
    """Recursively drop execution-specific keys from a config mapping."""
    if isinstance(value, Mapping):
        return {
            key: strip_volatile(item)
            for key, item in value.items()
            if key not in VOLATILE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [strip_volatile(item) for item in value]
    if isinstance(value, PurePath):
        return str(value)
    return value


def recipe_hash(recipe: Mapping[str, Any]) -> str:
    """Hash the reusable recipe definition, ignoring output locations."""
    return sha256_canonical(strip_volatile(recipe))


def config_hash(
    recipe: Mapping[str, Any],
    *,
    seed: int,
    model_id: str,
    model_revision: str,
    backend: str,
    adapter_name: str,
    adapter_version: str,
) -> str:
    """Hash everything that must match for a run to be considered equivalent."""
    return sha256_canonical(
        {
            "recipe_hash": recipe_hash(recipe),
            "seed": seed,
            "model_id": model_id,
            "model_revision": model_revision,
            "backend": backend,
            "adapter_name": adapter_name,
            "adapter_version": adapter_version,
        }
    )


def compute_env_digest(extra: Mapping[str, Any] | None = None) -> str:
    facts: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": sys.executable,
    }
    if extra:
        facts["extra"] = dict(extra)
    return sha256_canonical(facts)


def detect_code_commit(cwd: str | os.PathLike[str] | None = None) -> str:
    """Return the current git commit, or "" when the tree has no commit yet."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout.strip()
