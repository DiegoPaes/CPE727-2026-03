"""Fábrica (Factory) e registro modular de modelos PyTorch para séries temporais."""

from __future__ import annotations

from typing import Any, Dict, List, Type

from ai.models.base import BaseTimeSeriesForecaster
from ai.models.cnn_gru import CNN1DGRUForecaster
from ai.models.gru import GRUForecaster, RegularizedGRUForecaster, StandardGRUForecaster
from ai.models.lstm import LSTMForecaster
from ai.models.mlp import MLPBaselineForecaster

MODEL_REGISTRY: Dict[str, Type[BaseTimeSeriesForecaster]] = {
    "mlp_baseline": MLPBaselineForecaster,
    "mlp": MLPBaselineForecaster,
    "gru_standard": StandardGRUForecaster,
    "gru_unregularized": StandardGRUForecaster,
    "gru_regularized": RegularizedGRUForecaster,
    "gru": GRUForecaster,
    "cnn1d_gru": CNN1DGRUForecaster,
    "cnn_gru": CNN1DGRUForecaster,
    "lstm": LSTMForecaster,
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "mlp_baseline": "MLP Simples (Baseline)",
    "mlp": "MLP Simples (Baseline)",
    "gru_standard": "GRU Padrão (Sem Reg.)",
    "gru_unregularized": "GRU Padrão (Sem Reg.)",
    "gru_regularized": "GRU com Regularização",
    "gru": "GRU com Regularização",
    "cnn1d_gru": "Híbrido CNN1D + GRU",
    "cnn_gru": "Híbrido CNN1D + GRU",
    "lstm": "LSTM",
}

DEFAULT_MODEL_LIST: List[str] = [
    "mlp_baseline",
    "gru_standard",
    "gru_regularized",
    "cnn1d_gru",
]


def get_model_display_name(model_name: str) -> str:
    """Retorna rótulo legível para gráficos e relatórios."""
    key = model_name.lower().strip()
    return MODEL_DISPLAY_NAMES.get(key, model_name.upper())


def _merge_model_config(key: str, model_cfg: Dict[str, Any] | None) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Mescla configurações globais de `model_cfg` com o bloco específico `model_cfg[key]`,
    removendo chaves estruturais e blocos de outras arquiteturas.
    """
    cfg = dict(model_cfg or {})
    excluded = set(MODEL_REGISTRY.keys()) | {"name", "names"}
    merged = {k: v for k, v in cfg.items() if k not in excluded}
    arch_specific = cfg.get(key, {})
    if isinstance(arch_specific, dict):
        merged.update(arch_specific)
    else:
        arch_specific = {}
    return merged, arch_specific


def resolve_model_training_params(
    model_name: str,
    model_cfg: Dict[str, Any] | None,
    train_cfg: Dict[str, Any],
) -> Dict[str, float]:
    """
    Resolve hiperparâmetros de otimização (`lr` e `weight_decay`) por arquitetura.

    Para ablação científica fiel:
    - `gru_standard`, `gru_unregularized`, `mlp_baseline` e `mlp` usam `weight_decay = 0.0`
      a menos que especificado explicitamente em `model_cfg[key]`.
    - `gru_regularized` usa pelo menos `5e-4` (ou o valor explícito de `model_cfg[key]`).
    """
    key = model_name.lower().strip()
    _, arch_specific = _merge_model_config(key, model_cfg)

    lr = float(arch_specific.get("lr", train_cfg.get("lr", 1e-3)))
    base_wd = float(train_cfg.get("weight_decay", 1e-4))

    if "weight_decay" in arch_specific:
        weight_decay = float(arch_specific["weight_decay"])
    elif key in ("gru_standard", "gru_unregularized", "mlp_baseline", "mlp"):
        weight_decay = 0.0
    elif key == "gru_regularized":
        weight_decay = max(5e-4, base_wd)
    else:
        weight_decay = base_wd

    return {"lr": lr, "weight_decay": weight_decay}


def build_model(
    model_name: str,
    input_size: int,
    horizon: int,
    output_size: int = 1,
    model_cfg: Dict[str, Any] | None = None,
    lookback: int = 48,
) -> BaseTimeSeriesForecaster:
    """
    Instancia um modelo registrado a partir do dicionário de configuração.
    """
    key = model_name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Modelo '{model_name}' não suportado. Modelos disponíveis: {list(MODEL_REGISTRY.keys())}"
        )

    merged, arch_specific = _merge_model_config(key, model_cfg)
    model_cls = MODEL_REGISTRY[key]

    hidden_size = int(merged.get("hidden_size", 64))
    num_layers = int(merged.get("num_layers", 2))
    bidirectional = bool(merged.get("bidirectional", False))

    if model_cls is MLPBaselineForecaster:
        mlp_dropout = float(arch_specific.get("dropout", 0.0))
        return MLPBaselineForecaster(
            input_size=input_size,
            lookback=lookback,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            output_size=output_size,
            dropout=mlp_dropout,
        )

    if model_cls is StandardGRUForecaster:
        return StandardGRUForecaster(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            output_size=output_size,
            dropout=0.0,
            bidirectional=bidirectional,
        )

    if model_cls is RegularizedGRUForecaster:
        default_reg_drop = 0.25 if key == "gru_regularized" else 0.20
        reg_dropout = float(arch_specific.get("dropout", merged.get("dropout", default_reg_drop)))
        return RegularizedGRUForecaster(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            output_size=output_size,
            dropout=reg_dropout,
            bidirectional=bidirectional,
            head_hidden_size=merged.get("head_hidden_size", None),
            input_dropout=merged.get("input_dropout", None),
        )

    if model_cls is CNN1DGRUForecaster:
        return CNN1DGRUForecaster(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            output_size=output_size,
            dropout=float(merged.get("dropout", 0.20)),
            bidirectional=bidirectional,
            cnn_channels=int(merged.get("cnn_channels", hidden_size)),
            kernel_size=int(merged.get("kernel_size", 5)),
            head_hidden_size=merged.get("head_hidden_size", None),
        )

    # Fallback para LSTMForecaster ou outros modelos compatíveis
    return model_cls(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        horizon=horizon,
        output_size=output_size,
        dropout=float(merged.get("dropout", 0.20)),
        bidirectional=bidirectional,
        head_hidden_size=merged.get("head_hidden_size", None),
    )
