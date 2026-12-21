"""Tasks. Importing this package registers all built-in tasks."""

from . import headline, qa, sentiment  # noqa: F401

__all__ = ["headline", "qa", "sentiment"]
