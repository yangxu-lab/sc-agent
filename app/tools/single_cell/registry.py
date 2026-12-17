"""Whitelisted deterministic tools for the SC-MAS Data Analysis Agent.

The agent may only request tools registered here. Every tool has a strict
Pydantic parameter model; unknown or out-of-range parameters are rejected.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .clustering import run_leiden, run_neighbors, run_pca, run_umap
from .inspection import inspect_adata
from .markers import rank_markers
from .preprocessing import (
    compute_qc_metrics,
    filter_cells_and_genes,
    normalize_and_log,
    select_highly_variable_genes,
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InspectArgs(_StrictModel):
    head: int = Field(default=5, ge=1, le=20)


class QCArgs(_StrictModel):
    mito_pattern: str = "^MT-"
    percent_top: list[int] | None = None

    @field_validator("percent_top")
    @classmethod
    def _positive_percent_top(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and any(v <= 0 for v in value):
            raise ValueError("percent_top entries must be positive integers")
        return value


class FilterArgs(_StrictModel):
    min_genes: int | None = Field(default=200, ge=0)
    min_cells: int | None = Field(default=3, ge=0)
    max_genes: int | None = Field(default=None, ge=0)
    max_total_counts: int | None = Field(default=None, ge=0)
    max_pct_mt: float | None = Field(default=None, ge=0.0, le=100.0)


class NormalizeArgs(_StrictModel):
    target_sum: float = Field(default=1e4, gt=0)


class HVGArgs(_StrictModel):
    n_top_genes: int = Field(default=2000, ge=1)
    flavor: Literal["seurat", "cell_ranger"] = "seurat"


class PCAArgs(_StrictModel):
    n_comps: int = Field(default=50, ge=1)
    use_highly_variable: bool = True
    random_state: int = 0


class NeighborsArgs(_StrictModel):
    n_neighbors: int = Field(default=10, ge=2)
    n_pcs: int | None = Field(default=40, ge=1)
    random_state: int = 0


class UMAPArgs(_StrictModel):
    min_dist: float = Field(default=0.5, ge=0.0, le=1.0)
    random_state: int = 0


class LeidenArgs(_StrictModel):
    resolution: float = Field(default=1.0, gt=0)
    key_added: str = "leiden"
    random_state: int = 0


class MarkersArgs(_StrictModel):
    groupby: str = "leiden"
    method: Literal["wilcoxon", "t-test", "t-test_overestim_var"] = "wilcoxon"
    n_genes: int = Field(default=25, ge=1)
    key_added: str = "rank_genes_groups"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[..., Any]
    returns_dataframe: bool = False


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "inspect_dataset": ToolSpec(
        name="inspect_dataset",
        description=(
            "Read-only summary of the AnnData structure: dimensions, obs/var "
            "columns, X format and warnings. No mutation."
        ),
        args_model=InspectArgs,
        func=inspect_adata,
    ),
    "compute_qc_metrics": ToolSpec(
        name="compute_qc_metrics",
        description=(
            "Compute per-cell QC metrics (n_genes_by_counts, total_counts, "
            "pct_counts_mt). No prerequisites."
        ),
        args_model=QCArgs,
        func=compute_qc_metrics,
    ),
    "filter_cells_and_genes": ToolSpec(
        name="filter_cells_and_genes",
        description=(
            "Filter low-quality cells and rarely detected genes. Requires "
            "compute_qc_metrics first."
        ),
        args_model=FilterArgs,
        func=filter_cells_and_genes,
    ),
    "normalize_and_log": ToolSpec(
        name="normalize_and_log",
        description="Normalize total counts per cell and apply log1p.",
        args_model=NormalizeArgs,
        func=normalize_and_log,
    ),
    "select_highly_variable_genes": ToolSpec(
        name="select_highly_variable_genes",
        description=(
            "Select highly variable genes. Requires normalize_and_log first."
        ),
        args_model=HVGArgs,
        func=select_highly_variable_genes,
    ),
    "run_pca": ToolSpec(
        name="run_pca",
        description=(
            "Run PCA. Requires normalize_and_log; if use_highly_variable=True "
            "also requires select_highly_variable_genes."
        ),
        args_model=PCAArgs,
        func=run_pca,
    ),
    "run_neighbors": ToolSpec(
        name="run_neighbors",
        description="Build the kNN graph. Requires run_pca.",
        args_model=NeighborsArgs,
        func=run_neighbors,
    ),
    "run_umap": ToolSpec(
        name="run_umap",
        description="Compute UMAP coordinates. Requires run_neighbors.",
        args_model=UMAPArgs,
        func=run_umap,
    ),
    "run_leiden": ToolSpec(
        name="run_leiden",
        description="Run Leiden clustering. Requires run_neighbors.",
        args_model=LeidenArgs,
        func=run_leiden,
    ),
    "rank_markers": ToolSpec(
        name="rank_markers",
        description=(
            "Rank marker genes per group. Requires normalize_and_log; "
            "groupby must be an existing obs column (e.g. 'leiden' after "
            "run_leiden)."
        ),
        args_model=MarkersArgs,
        func=rank_markers,
        returns_dataframe=True,
    ),
}


def allowed_tools() -> list[str]:
    """Return the whitelist of allowed tool names."""
    return sorted(TOOL_REGISTRY)


def get_tool(name: str) -> ToolSpec:
    """Return a tool spec or raise a descriptive error."""
    try:
        return TOOL_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"Unknown tool '{name}'. Allowed tools: {', '.join(allowed_tools())}"
        ) from None


def validate_step_params(tool_name: str, params: dict[str, Any]) -> BaseModel:
    """Validate one step's parameters using the tool's Pydantic model."""
    spec = get_tool(tool_name)
    return spec.args_model.model_validate(params or {})
