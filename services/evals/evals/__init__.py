"""Evaluation framework for the RAG server. See docs/internal for the design."""

from evals.config import DatasetName, EvalConfig
from evals.datasets.registry import list_available as list_available_datasets
from evals.datasets.registry import load_datasets
from evals.runner import EvaluationRunner, run_evaluation

__all__ = [
    "DatasetName",
    "EvalConfig",
    "EvaluationRunner",
    "list_available_datasets",
    "load_datasets",
    "run_evaluation",
]
