"""Hashing stability tests: recipe vs execution identity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.hashing import (
    compute_env_digest,
    config_hash,
    recipe_hash,
    sha256_bytes,
    sha256_file,
    sha256_tree,
    tree_size,
)


def hash_config(recipe: dict, **overrides) -> str:
    values = {
        "seed": 7,
        "model_id": "tiny-random",
        "model_revision": "commit-abc123",
        "backend": "custom",
        "adapter_name": "tiny-random-int4-wiring",
        "adapter_version": "0.1.0",
    }
    values.update(overrides)
    return config_hash(recipe, **values)


class HashingTest(unittest.TestCase):
    def test_recipe_hash_ignores_key_order(self) -> None:
        left = {"name": "x", "scheme": {"bits": 4, "group_size": 128}}
        right = {"scheme": {"group_size": 128, "bits": 4}, "name": "x"}
        self.assertEqual(recipe_hash(left), recipe_hash(right))

    def test_config_hash_ignores_output_location(self) -> None:
        left = {"name": "x", "output": {"dir": "/tmp/a", "format": "json"}}
        right = {"name": "x", "output": {"dir": "/tmp/b", "format": "json"}}
        self.assertEqual(hash_config(left), hash_config(right))

    def test_config_hash_ignores_execution_timestamps(self) -> None:
        left = {"name": "x", "created_at": "2026-01-01T00:00:00Z"}
        right = {"name": "x", "created_at": "2027-01-01T00:00:00Z"}
        self.assertEqual(hash_config(left), hash_config(right))

    def test_config_hash_changes_with_semantics(self) -> None:
        base = {"name": "x", "scheme": {"bits": 4}}
        other_bits = {"name": "x", "scheme": {"bits": 8}}
        self.assertNotEqual(hash_config(base), hash_config(other_bits))
        self.assertNotEqual(hash_config(base), hash_config(base, seed=8))
        self.assertNotEqual(
            hash_config(base), hash_config(base, adapter_name="another-adapter")
        )

    def test_file_and_bytes_digests_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blob.bin"
            payload = b"crucible" * 1000
            path.write_bytes(payload)
            self.assertEqual(sha256_bytes(payload), sha256_file(path))

    def test_env_digest_is_stable_within_process(self) -> None:
        self.assertEqual(compute_env_digest(), compute_env_digest())
        self.assertNotEqual(
            compute_env_digest(), compute_env_digest({"cuda": "absent"})
        )

    def test_tree_digest_is_order_independent_and_content_sensitive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text('{"a": 1}', encoding="utf-8")
            (root / "weights.bin").write_bytes(b"\x00\x01")
            first = sha256_tree(root)
            self.assertEqual(first, sha256_tree(root))
            self.assertEqual(tree_size(root), 8 + 2)

            (root / "weights.bin").write_bytes(b"\x00\x02")
            self.assertNotEqual(first, sha256_tree(root))

    def test_tree_digest_changes_with_relative_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"same")
            before = sha256_tree(root)
            (root / "a.txt").rename(root / "b.txt")
            self.assertNotEqual(before, sha256_tree(root))


if __name__ == "__main__":
    unittest.main()
