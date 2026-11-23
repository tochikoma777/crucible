"""Core errors shared by schema, hashing, and storage."""


class CrucibleError(Exception):
    """Base class for Crucible domain errors."""


class SchemaError(CrucibleError, ValueError):
    """A Run Record or contract object does not satisfy the schema."""


class DuplicateRunError(CrucibleError, RuntimeError):
    """A different record already exists under the same run_id."""
