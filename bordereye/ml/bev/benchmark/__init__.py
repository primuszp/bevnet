"""Reproducible benchmark API, independent of training and inference."""
from .wisar22 import evaluate_predictions

__all__ = ["evaluate_predictions"]
