"""Módulo de arquiteturas neurais PyTorch para séries temporais."""

from ai.models.base import BaseTimeSeriesForecaster
from ai.models.cnn_gru import CNN1DGRUForecaster
from ai.models.factory import (
    DEFAULT_MODEL_LIST,
    MODEL_DISPLAY_NAMES,
    MODEL_REGISTRY,
    build_model,
    get_model_display_name,
    resolve_model_training_params,
)
from ai.models.gru import GRUForecaster, RegularizedGRUForecaster, StandardGRUForecaster
from ai.models.lstm import LSTMForecaster
from ai.models.mlp import MLPBaselineForecaster

__all__ = [
    "BaseTimeSeriesForecaster",
    "CNN1DGRUForecaster",
    "DEFAULT_MODEL_LIST",
    "GRUForecaster",
    "LSTMForecaster",
    "MLPBaselineForecaster",
    "MODEL_DISPLAY_NAMES",
    "MODEL_REGISTRY",
    "RegularizedGRUForecaster",
    "StandardGRUForecaster",
    "build_model",
    "get_model_display_name",
    "resolve_model_training_params",
]
