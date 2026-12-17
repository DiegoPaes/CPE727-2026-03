#!/usr/bin/env python3
"""
Entrypoint de linha de comando (CLI) via `argparse` para execução do pipeline
de predição de séries temporais (MLP Baseline, GRU Padrão, GRU Regularizada, CNN1D+GRU e LSTM)
sobre `data/compressor.csv`.

Exemplos de uso suportados:
    python ai/run.py --config ai/config.yaml
    python run.py --config ai/config.yaml
    python run.py --"ai/config.yaml"
    python run.py --config ai/config.yaml --model all --n-splits 5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Garante que a raiz do repositório esteja no sys.path mesmo rodando de dentro de ai/
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.pipeline.pipeline import TimeSeriesPipeline, load_yaml_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline Modular de Predição de Séries Temporais "
            "(MLP Baseline, GRU Padrão, GRU Regularizada, CNN1D+GRU) — TimeSeriesSplit Sem Data Leakage."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=None,
        help="Caminho para o arquivo de configuração .yaml (ex.: ai/config.yaml).",
    )
    parser.add_argument(
        "config_pos",
        nargs="?",
        type=str,
        default=None,
        help="Caminho posicional opcional para o arquivo .yaml (alternativa a --config).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Sobrescreve o(s) modelo(s) do YAML: 'all', 'both', nome único "
            "('mlp_baseline', 'gru_standard', 'gru_regularized', 'cnn1d_gru', 'lstm') "
            "ou lista separada por vírgulas."
        ),
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=None,
        help="Sobrescreve o número de folds do TimeSeriesSplit.",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Desativa a validação cruzada temporal e executa split cronológico único.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Sobrescreve o número de épocas de treinamento.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Sobrescreve o tamanho do lote (batch_size).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Sobrescreve a taxa de aprendizado (learning rate).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Sobrescreve o dispositivo ('auto', 'cuda' ou 'cpu').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sobrescreve a semente global de reprodutibilidade.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Sobrescreve o diretório de saída dos resultados.",
    )
    return parser


def resolve_config_arg(
    args: argparse.Namespace, unknown_args: List[str]
) -> str:
    """
    Resolve o caminho do arquivo YAML suportando:
    1. `--config caminho.yaml` / `-c caminho.yaml`
    2. `python run.py --"caminho.yaml"` (onde o próprio caminho vem prefixado por `--`)
    3. `python run.py caminho.yaml` (argumento posicional)
    """
    if args.config:
        return args.config
    if args.config_pos:
        return args.config_pos

    for token in unknown_args:
        if token.startswith("--") and len(token) > 2:
            candidate = token[2:].strip().strip('"').strip("'")
            if candidate.lower().endswith((".yaml", ".yml")) or Path(candidate).exists():
                return candidate
        elif token.startswith("-") and len(token) > 1:
            candidate = token[1:].strip().strip('"').strip("'")
            if candidate.lower().endswith((".yaml", ".yml")) or Path(candidate).exists():
                return candidate

    default_cfg = REPO_ROOT / "ai" / "config.yaml"
    if default_cfg.is_file():
        return str(default_cfg)

    raise SystemExit(
        "Erro: informe o caminho do arquivo YAML via `python run.py --config ai/config.yaml` "
        "ou `python run.py --\"ai/config.yaml\"`."
    )


def apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Aplica sobrescritas opcionais de linha de comando sobre o dicionário carregado do YAML."""
    cfg.setdefault("experiment", {})
    cfg.setdefault("model", {})
    cfg.setdefault("training", {})
    cfg.setdefault("cv", {})

    if args.model is not None:
        raw_m = args.model.lower().strip()
        if raw_m == "all":
            cfg["model"]["names"] = [
                "mlp_baseline",
                "gru_standard",
                "gru_regularized",
                "cnn1d_gru",
            ]
            cfg["model"].pop("name", None)
        elif raw_m == "both":
            cfg["model"]["names"] = ["gru", "lstm"]
            cfg["model"].pop("name", None)
        elif "," in raw_m:
            cfg["model"]["names"] = [m.strip() for m in raw_m.split(",") if m.strip()]
            cfg["model"].pop("name", None)
        else:
            cfg["model"]["name"] = raw_m
            cfg["model"].pop("names", None)

    if args.n_splits is not None:
        cfg["cv"]["enabled"] = True
        cfg["cv"]["n_splits"] = args.n_splits
    if args.no_cv:
        cfg["cv"]["enabled"] = False

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.device is not None:
        cfg["experiment"]["device"] = args.device
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir

    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = build_arg_parser()
    args, unknown = parser.parse_known_args(argv)
    config_path = resolve_config_arg(args, unknown)

    cfg = load_yaml_config(config_path)
    cfg = apply_cli_overrides(cfg, args)

    pipeline = TimeSeriesPipeline(cfg)
    report = pipeline.run()

    print("\n" + "=" * 92)
    print("RESUMO DE DESEMPENHO DOS MODELOS (ESCALA FÍSICA ORIGINAL — SEM DATA LEAKAGE)")
    print("=" * 92)
    if report.get("cv_enabled"):
        n_splits = report.get("n_splits", 5)
        for model_name, m_info in report["models"].items():
            cv_s = m_info["cv_summary"]
            oof_m = m_info["oof"]["metrics_physical"]
            print(
                f"[{model_name.upper():15s} | CV {n_splits}-FOLD] "
                f"RMSE: {cv_s['RMSE']['mean']:.4f}±{cv_s['RMSE']['std']:.4f} | "
                f"MAE: {cv_s['MAE']['mean']:.4f}±{cv_s['MAE']['std']:.4f} | "
                f"MAPE: {cv_s['MAPE_pct']['mean']:.2f}% | "
                f"sMAPE: {cv_s['sMAPE_pct']['mean']:.2f}% | "
                f"R²: {cv_s['R2']['mean']:.4f}"
            )
            print(
                f"[{model_name.upper():15s} | OOF-CV   ] "
                f"RMSE: {oof_m['RMSE']:.4f} | MAE: {oof_m['MAE']:.4f} | "
                f"MAPE: {oof_m['MAPE_pct']:.2f}% | sMAPE: {oof_m['sMAPE_pct']:.2f}% | R²: {oof_m['R2']:.4f}"
            )
            if m_info.get("test") is not None:
                test_m = m_info["test"]["metrics_physical"]
                print(
                    f"[{model_name.upper():15s} | TEST     ] "
                    f"RMSE: {test_m['RMSE']:.4f} | MAE: {test_m['MAE']:.4f} | "
                    f"MAPE: {test_m['MAPE_pct']:.2f}% | sMAPE: {test_m['sMAPE_pct']:.2f}% | R²: {test_m['R2']:.4f}"
                )
            print("-" * 92)
    else:
        for model_name, m_info in report["models"].items():
            val_m = m_info["val"]["metrics_physical"]
            print(
                f"[{model_name.upper():15s} | VAL ] Melhor Época: {m_info['best_epoch']:02d} | "
                f"RMSE: {val_m['RMSE']:.4f} | MAE: {val_m['MAE']:.4f} | "
                f"MAPE: {val_m['MAPE_pct']:.2f}% | sMAPE: {val_m['sMAPE_pct']:.2f}% | R²: {val_m['R2']:.4f}"
            )
            if m_info.get("test") is not None:
                test_m = m_info["test"]["metrics_physical"]
                print(
                    f"[{model_name.upper():15s} | TEST] Melhor Época: {m_info['best_epoch']:02d} | "
                    f"RMSE: {test_m['RMSE']:.4f} | MAE: {test_m['MAE']:.4f} | "
                    f"MAPE: {test_m['MAPE_pct']:.2f}% | sMAPE: {test_m['sMAPE_pct']:.2f}% | R²: {test_m['R2']:.4f}"
                )
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
