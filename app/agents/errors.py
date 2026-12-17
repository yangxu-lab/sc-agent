"""Exceptions for SC-MAS agents."""
from __future__ import annotations


class SCMASError(Exception):
    """Base error for SC-MAS."""


class PlanGenerationError(SCMASError):
    """The LLM could not produce a valid analysis plan."""


class PlanValidationError(SCMASError):
    """A plan violated the tool whitelist, parameter schema, or prerequisites."""


class ToolExecutionError(SCMASError):
    """A deterministic tool failed while executing a plan."""
