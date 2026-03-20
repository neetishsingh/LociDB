"""LociDB — a cognitive database for LLM memory and agent context."""

from .core.conflict import ConflictWarning
from .core.db import LociDB
from .core.edge import MemoryEdge
from .core.health import HealthReport
from .core.node import MemoryNode

__version__ = "0.2.0"
__all__ = ["LociDB", "MemoryNode", "MemoryEdge", "ConflictWarning", "HealthReport"]
