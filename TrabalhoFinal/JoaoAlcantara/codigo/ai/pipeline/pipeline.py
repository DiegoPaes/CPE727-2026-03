"""
Orquestrador principal do pipeline modular de predição de séries temporais
(MLP Baseline, GRU Padrão, GRU Regularizada, CNN1D+GRU e LSTM) sem Data Leakage em PyTorch puro.
"""

from __future__ import annotations

import copy
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml

from ai.evaluation.evaluator import ModelEvaluator
from ai.loader.data_loader import CompressorDataLoader
from ai.models.factory import (
    DEFAULT_MODEL_LIST,
    build_model,
    get_model_display_name,
    resolve_model_training_params,
)
from ai.preprocessing.dataset import create_dataloaders
from ai.preprocessing.preprocessor import TimeSeriesPreprocessor
from ai.training.trainer import PyTorchTrainer, TrainingHistory

logger = logging.getLogger(__name__)

METRICS_KEYS = ["MAE", "RMSE", "MSE", "MAPE_pct", "sMAPE_pct", "R2"]


def set_global_seed(seed: int = 42) -> None:
    """Fixa sementes globais de Python, NumPy e PyTorch para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolve o dispositivo PyTorch ('auto', 'cuda' ou 'cpu')."""
    key = device_str.lower().strip()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if key.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA solicitado mas não disponível; utilizando CPU.")
        return torch.device("cpu")
    return torch.device(key)


def load_yaml_config(config_path: str | Path) -> Dict[str, Any]:
    """
    Carrega e valida com segurança (yaml.safe_load) o arquivo de configuração .yaml.
    """
    raw = Path(config_path)
    repo_root = Path(__file__).resolve().parents[2]
    ai_root = Path(__file__).resolve().parents[1]

    candidates = []
    if raw.is_absolute():
        candidates.append(raw.resolve())
    else:
        candidates.extend([
            (Path.cwd() / raw).resolve(),
            (repo_root / raw).resolve(),
            (ai_root / raw).resolve(),
            (ai_root / "configs" / raw.name).resolve(),
        ])

    resolved: Path | None = None
    for cand in candidates:
        if cand.is_file() and cand.suffix.lower() in (".yaml", ".yml"):
            resolved = cand
            break

    if resolved is None:
        raise FileNotFoundError(
            f"Arquivo de configuração YAML não encontrado: '{config_path}'. "
            f"Caminhos verificados: {[str(c) for c in candidates]}"
        )

    with open(resolved, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"O arquivo YAML '{resolved}' deve conter um dicionário na raiz.")

    cfg["_config_path"] = str(resolved)
    return cfg


def _strip_internal_eval_fields(eval_dict: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Remove referências internas em memória (ex. DataFrames/arrays) antes da serialização JSON."""
    if eval_dict is None:
        return None
    return {k: v for k, v in eval_dict.items() if not k.startswith("_")}


class TimeSeriesPipeline:
    """
    Pipeline completo e modular de predição de séries temporais para os sensores do compressor.

    Suporta Validação Cruzada Temporal (`TimeSeriesSplit`) livre de data leakage
    e modo holdout clássico (`cv.enabled = false`), com exportação de todos os
    gráficos em PDF e seus respectivos valores em CSV.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.repo_root = Path(__file__).resolve().parents[2]

        exp_cfg = self.config.get("experiment", {})
        self.seed = int(exp_cfg.get("seed", 42))
        self.device = resolve_device(str(exp_cfg.get("device", "auto")))

        out_dir_raw = exp_cfg.get("output_dir", "results/ai")
        out_path = Path(out_dir_raw)
        self.output_dir = (
            out_path.resolve() if out_path.is_absolute() else (self.repo_root / out_path).resolve()
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_model_names(self) -> List[str]:
        model_cfg = self.config.get("model", {})
        if isinstance(model_cfg, str):
            raw = model_cfg.lower().strip()
            if raw == "all":
                return list(DEFAULT_MODEL_LIST)
            if raw == "both":
                return ["gru", "lstm"]
            return [m.strip() for m in raw.split(",") if m.strip()]

        names = model_cfg.get("names") or model_cfg.get("name") or list(DEFAULT_MODEL_LIST)
        if isinstance(names, str):
            raw = names.lower().strip()
            if raw == "all":
                return list(DEFAULT_MODEL_LIST)
            if raw == "both":
                return ["gru", "lstm"]
            return [m.strip() for m in raw.split(",") if m.strip()]
        return [str(n).lower().strip() for n in names]

    def _build_preprocessor(self, prep_cfg: Dict[str, Any]) -> TimeSeriesPreprocessor:
        return TimeSeriesPreprocessor(
            feature_cols=prep_cfg.get("feature_cols", None),
            target_cols=prep_cfg.get("target_cols", "act_poly_eff"),
            resample_freq=prep_cfg.get("resample_freq", "5min"),
            filter_physical_anomalies=bool(prep_cfg.get("filter_physical_anomalies", True)),
            min_power_kw=float(prep_cfg.get("min_power_kw", 4000.0)),
            min_press_ratio=float(prep_cfg.get("min_press_ratio", 1.05)),
            min_eff_pct=float(prep_cfg.get("min_eff_pct", 50.0)),
            max_eff_pct=float(prep_cfg.get("max_eff_pct", 100.0)),
            train_ratio=float(prep_cfg.get("train_ratio", 0.70)),
            val_ratio=float(prep_cfg.get("val_ratio", 0.15)),
            test_ratio=float(prep_cfg.get("test_ratio", 0.15)),
            split_gap_steps=int(prep_cfg.get("split_gap_steps", 1)),
            max_ffill_steps=int(prep_cfg.get("max_ffill_steps", 3)),
            scaler_type=str(prep_cfg.get("scaler_type", "standard")),
        )

    def _build_trainer(
        self,
        model: torch.nn.Module,
        model_name: str,
        train_cfg: Dict[str, Any],
        lr: float,
        weight_decay: float,
        checkpoint_dir: Path,
    ) -> PyTorchTrainer:
        return PyTorchTrainer(
            model=model,
            model_name=model_name,
            device=self.device,
            epochs=int(train_cfg.get("epochs", 25)),
            lr=lr,
            weight_decay=weight_decay,
            loss_fn_name=str(train_cfg.get("loss", "huber")),
            optimizer_name=str(train_cfg.get("optimizer", "adamw")),
            scheduler_name=str(train_cfg.get("scheduler", "reduce_on_plateau")),
            scheduler_patience=int(train_cfg.get("scheduler_patience", 3)),
            scheduler_factor=float(train_cfg.get("scheduler_factor", 0.5)),
            min_lr=float(train_cfg.get("min_lr", 1e-6)),
            grad_clip_norm=float(train_cfg.get("grad_clip_norm", 1.0)),
            early_stopping_patience=int(train_cfg.get("early_stopping_patience", 6)),
            early_stopping_min_delta=float(train_cfg.get("early_stopping_min_delta", 1e-5)),
            checkpoint_dir=checkpoint_dir,
        )

    def _run_holdout(
        self,
        df_raw: pd.DataFrame,
        preprocessor: TimeSeriesPreprocessor,
        model_names: List[str],
    ) -> Dict[str, Any]:
        exp_cfg = self.config.get("experiment", {})
        win_cfg = self.config.get("windowing", {})
        model_cfg = self.config.get("model", {})
        train_cfg = self.config.get("training", {})

        splits = preprocessor.process(df_raw)
        lookback = int(win_cfg.get("lookback", 48))
        horizon = int(win_cfg.get("horizon", 1))
        batch_size = int(train_cfg.get("batch_size", 128))
        grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))

        dataloaders = create_dataloaders(
            splits=splits,
            lookback=lookback,
            horizon=horizon,
            stride_train=int(win_cfg.get("stride_train", 1)),
            stride_eval=int(win_cfg.get("stride_eval", 1)),
            batch_size=batch_size,
            num_workers=int(train_cfg.get("num_workers", 0)),
            pin_memory=bool(train_cfg.get("pin_memory", True)),
        )

        input_size = len(splits.feature_cols)
        output_size = len(splits.target_cols)

        evaluator = ModelEvaluator(
            target_scaler=splits.target_scaler,
            target_cols=splits.target_cols,
            base_output_dir=self.output_dir,
            device=self.device,
            plot_format=exp_cfg.get("plot_format", "pdf"),
        )

        models_results: Dict[str, Any] = {}
        comparison_rows: List[Dict[str, Any]] = []
        val_preds_by_model: Dict[str, np.ndarray] = {}
        val_timestamps = None
        val_y_true = None
        test_preds_by_model: Dict[str, np.ndarray] = {}
        test_timestamps = None
        test_y_true = None

        for model_name in model_names:
            set_global_seed(self.seed)
            model_dir = evaluator.get_model_output_dir(model_name)
            model_ckpt_dir = model_dir / "checkpoints"
            model_ckpt_dir.mkdir(parents=True, exist_ok=True)

            model = build_model(
                model_name=model_name,
                input_size=input_size,
                horizon=horizon,
                output_size=output_size,
                model_cfg=model_cfg if isinstance(model_cfg, dict) else {},
                lookback=lookback,
            )
            opt_params = resolve_model_training_params(
                model_name=model_name,
                model_cfg=model_cfg if isinstance(model_cfg, dict) else {},
                train_cfg=train_cfg,
            )
            trainer = self._build_trainer(
                model=model,
                model_name=model_name,
                train_cfg=train_cfg,
                lr=opt_params["lr"],
                weight_decay=opt_params["weight_decay"],
                checkpoint_dir=model_ckpt_dir,
            )

            history = trainer.fit(
                train_loader=dataloaders["train"],
                val_loader=dataloaders["val"],
            )
            evaluator.plot_training_history(history, grad_clip_norm=grad_clip_norm)

            val_eval = evaluator.evaluate_split(
                model=model,
                model_name=model_name,
                split_name="val",
                loader=dataloaders["val"],
            )
            comparison_rows.append({
                "model": model_name,
                "display_name": get_model_display_name(model_name),
                "split": "val",
                "best_epoch": history.best_epoch,
                "best_val_loss_scaled": round(history.best_val_loss, 6),
                **val_eval["metrics_physical"],
            })
            val_preds_by_model[model_name] = val_eval["_y_pred_first"]
            if val_timestamps is None:
                val_timestamps = val_eval["_timestamps"]
                val_y_true = val_eval["_y_true_first"]

            test_eval = None
            if dataloaders["test"] is not None:
                test_eval = evaluator.evaluate_split(
                    model=model,
                    model_name=model_name,
                    split_name="test",
                    loader=dataloaders["test"],
                )
                comparison_rows.append({
                    "model": model_name,
                    "display_name": get_model_display_name(model_name),
                    "split": "test",
                    "best_epoch": history.best_epoch,
                    "best_val_loss_scaled": round(history.best_val_loss, 6),
                    **test_eval["metrics_physical"],
                })
                test_preds_by_model[model_name] = test_eval["_y_pred_first"]
                if test_timestamps is None:
                    test_timestamps = test_eval["_timestamps"]
                    test_y_true = test_eval["_y_true_first"]

            models_results[model_name] = {
                "display_name": get_model_display_name(model_name),
                "num_parameters": model.count_parameters(),
                "optimizer_params": opt_params,
                "best_epoch": history.best_epoch,
                "best_val_loss_scaled": history.best_val_loss,
                "checkpoint_path": history.checkpoint_path,
                "val": _strip_internal_eval_fields(val_eval),
                "test": _strip_internal_eval_fields(test_eval),
            }

        comparison_df = pd.DataFrame(comparison_rows)
        comparison_df.to_csv(self.output_dir / "metrics_comparison.csv", index=False)
        evaluator.plot_models_comparison(comparison_df)

        if val_timestamps is not None and val_y_true is not None and val_preds_by_model:
            evaluator.plot_multi_model_parity(
                timestamps=val_timestamps,
                y_true=val_y_true,
                preds_by_model=val_preds_by_model,
                target_name=splits.target_cols[0],
                split_name="val",
            )

        if test_timestamps is not None and test_y_true is not None and test_preds_by_model:
            evaluator.plot_multi_model_test_zoom(
                timestamps=test_timestamps,
                y_true=test_y_true,
                preds_by_model=test_preds_by_model,
                target_name=splits.target_cols[0],
            )
            evaluator.plot_multi_model_parity(
                timestamps=test_timestamps,
                y_true=test_y_true,
                preds_by_model=test_preds_by_model,
                target_name=splits.target_cols[0],
                split_name="test",
            )

        return {
            "config_path": self.config.get("_config_path"),
            "cv_enabled": False,
            "device": str(self.device),
            "seed": self.seed,
            "feature_cols": splits.feature_cols,
            "target_cols": splits.target_cols,
            "lookback": lookback,
            "horizon": horizon,
            "leakage_audit": splits.leakage_audit,
            "models": models_results,
        }

    def _run_cv(
        self,
        df_raw: pd.DataFrame,
        preprocessor: TimeSeriesPreprocessor,
        model_names: List[str],
    ) -> Dict[str, Any]:
        exp_cfg = self.config.get("experiment", {})
        win_cfg = self.config.get("windowing", {})
        model_cfg = self.config.get("model", {})
        train_cfg = self.config.get("training", {})
        cv_cfg = self.config.get("cv", {})

        n_splits = int(cv_cfg.get("n_splits", 5))
        max_train_size = cv_cfg.get("max_train_size", None)
        lookback = int(win_cfg.get("lookback", 48))
        horizon = int(win_cfg.get("horizon", 1))
        batch_size = int(train_cfg.get("batch_size", 128))
        stride_train = int(win_cfg.get("stride_train", 1))
        stride_eval = int(win_cfg.get("stride_eval", 1))
        num_workers = int(train_cfg.get("num_workers", 0))
        pin_memory = bool(train_cfg.get("pin_memory", True))
        grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))

        cv_splits = preprocessor.process_cv(
            df_raw,
            n_splits=n_splits,
            max_train_size=max_train_size,
        )

        # Construir DataLoaders por fold e tabela descritiva do TimeSeriesSplit
        fold_loaders_list: List[Dict[str, Any]] = []
        splits_info_rows: List[Dict[str, Any]] = []
        for fold_split in cv_splits.folds:
            loaders = create_dataloaders(
                splits=fold_split,
                lookback=lookback,
                horizon=horizon,
                stride_train=stride_train,
                stride_eval=stride_eval,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            fold_loaders_list.append(loaders)
            splits_info_rows.append({
                "fold": fold_split.fold_index,
                "train_start": str(fold_split.train_raw.index.min()),
                "train_end": str(fold_split.train_raw.index.max()),
                "train_rows": int(len(fold_split.train_raw)),
                "train_windows": int(len(loaders["train"].dataset)),
                "val_start": str(fold_split.val_raw.index.min()),
                "val_end": str(fold_split.val_raw.index.max()),
                "val_rows": int(len(fold_split.val_raw)),
                "val_windows": int(len(loaders["val"].dataset)),
                "test_start": str(fold_split.test_raw.index.min()) if fold_split.test_raw is not None else None,
                "test_end": str(fold_split.test_raw.index.max()) if fold_split.test_raw is not None else None,
                "test_windows": int(len(loaders["test"].dataset)) if loaders["test"] is not None else 0,
            })

        splits_info_df = pd.DataFrame(splits_info_rows)
        evaluator = ModelEvaluator(
            target_scaler=cv_splits.folds[-1].target_scaler,
            target_cols=cv_splits.target_cols,
            base_output_dir=self.output_dir,
            device=self.device,
            plot_format=exp_cfg.get("plot_format", "pdf"),
        )
        evaluator.plot_timeseries_split_diagram(splits_info_df)

        input_size = len(cv_splits.feature_cols)
        output_size = len(cv_splits.target_cols)

        models_results: Dict[str, Any] = {}
        all_folds_rows: List[Dict[str, Any]] = []
        cv_summary_rows: List[Dict[str, Any]] = []
        comparison_rows: List[Dict[str, Any]] = []
        val_preds_by_model: Dict[str, np.ndarray] = {}
        val_timestamps = None
        val_y_true = None
        test_preds_by_model: Dict[str, np.ndarray] = {}
        test_timestamps = None
        test_y_true = None

        for model_name in model_names:
            model_dir = evaluator.get_model_output_dir(model_name)
            model_ckpt_dir = model_dir / "checkpoints"
            model_ckpt_dir.mkdir(parents=True, exist_ok=True)

            opt_params = resolve_model_training_params(
                model_name=model_name,
                model_cfg=model_cfg if isinstance(model_cfg, dict) else {},
                train_cfg=train_cfg,
            )
            logger.info(
                "=== Iniciando CV (%d folds) para modelo [%s] (%s) | lr=%.2e | weight_decay=%.2e ===",
                n_splits,
                model_name.upper(),
                get_model_display_name(model_name),
                opt_params["lr"],
                opt_params["weight_decay"],
            )

            fold_histories: List[TrainingHistory] = []
            fold_metrics_rows: List[Dict[str, Any]] = []
            fold_results_json: List[Dict[str, Any]] = []
            oof_dfs: List[pd.DataFrame] = []
            test_eval: Optional[Dict[str, Any]] = None
            num_params = 0
            final_ckpt_path: Optional[str] = None

            for fold_split, loaders in zip(cv_splits.folds, fold_loaders_list):
                fold_idx = int(fold_split.fold_index or 1)
                set_global_seed(self.seed + fold_idx - 1)

                fold_dir = model_dir / f"fold_{fold_idx}"
                fold_ckpt_dir = fold_dir / "checkpoints"
                fold_ckpt_dir.mkdir(parents=True, exist_ok=True)

                model = build_model(
                    model_name=model_name,
                    input_size=input_size,
                    horizon=horizon,
                    output_size=output_size,
                    model_cfg=model_cfg if isinstance(model_cfg, dict) else {},
                    lookback=lookback,
                )
                num_params = model.count_parameters()

                trainer = self._build_trainer(
                    model=model,
                    model_name=model_name,
                    train_cfg=train_cfg,
                    lr=opt_params["lr"],
                    weight_decay=opt_params["weight_decay"],
                    checkpoint_dir=fold_ckpt_dir,
                )

                history = trainer.fit(
                    train_loader=loaders["train"],
                    val_loader=loaders["val"],
                )
                fold_histories.append(history)

                evaluator.plot_training_history(
                    history=history,
                    output_dir=fold_dir,
                    grad_clip_norm=grad_clip_norm,
                )

                fold_val_eval = evaluator.evaluate_split(
                    model=model,
                    model_name=model_name,
                    split_name="val",
                    loader=loaders["val"],
                    target_scaler_override=fold_split.target_scaler,
                    output_dir=fold_dir,
                )

                pred_df_fold = fold_val_eval["_pred_df"].copy()
                pred_df_fold.insert(0, "fold", fold_idx)
                oof_dfs.append(pred_df_fold)

                m_phys = fold_val_eval["metrics_physical"]
                fold_row = {
                    "model": model_name,
                    "display_name": get_model_display_name(model_name),
                    "fold": fold_idx,
                    "best_epoch": history.best_epoch,
                    "best_val_loss_scaled": round(history.best_val_loss, 6),
                    "num_train_windows": int(len(loaders["train"].dataset)),
                    "num_val_windows": int(len(loaders["val"].dataset)),
                    **m_phys,
                }
                fold_metrics_rows.append(fold_row)
                all_folds_rows.append(fold_row)
                fold_results_json.append({
                    "fold": fold_idx,
                    "best_epoch": history.best_epoch,
                    "best_val_loss_scaled": history.best_val_loss,
                    "checkpoint_path": history.checkpoint_path,
                    "val": _strip_internal_eval_fields(fold_val_eval),
                })

                # No último fold (mais dados históricos disponíveis), salva referência principal e avalia Teste Holdout
                if fold_idx == n_splits:
                    best_state = copy.deepcopy(model.state_dict())
                    best_model_ckpt = model_ckpt_dir / f"best_{model_name.lower()}.pt"
                    torch.save(best_state, best_model_ckpt)
                    final_ckpt_path = str(best_model_ckpt)

                    evaluator.plot_training_history(
                        history=history,
                        output_dir=model_dir,
                        grad_clip_norm=grad_clip_norm,
                    )
                    last_val_eval = evaluator.evaluate_split(
                        model=model,
                        model_name=model_name,
                        split_name="val",
                        loader=loaders["val"],
                        target_scaler_override=fold_split.target_scaler,
                        output_dir=model_dir,
                    )
                    val_preds_by_model[model_name] = last_val_eval["_y_pred_first"]
                    if val_timestamps is None:
                        val_timestamps = last_val_eval["_timestamps"]
                        val_y_true = last_val_eval["_y_true_first"]

                    if loaders["test"] is not None:
                        test_eval = evaluator.evaluate_split(
                            model=model,
                            model_name=model_name,
                            split_name="test",
                            loader=loaders["test"],
                            target_scaler_override=fold_split.target_scaler,
                            output_dir=model_dir,
                        )
                        test_preds_by_model[model_name] = test_eval["_y_pred_first"]
                        if test_timestamps is None:
                            test_timestamps = test_eval["_timestamps"]
                            test_y_true = test_eval["_y_true_first"]

            fold_metrics_df = pd.DataFrame(fold_metrics_rows)
            oof_concat_df = pd.concat(oof_dfs, axis=0, ignore_index=True)
            oof_eval = evaluator.evaluate_oof_predictions(model_name, oof_concat_df)
            evaluator.plot_model_cv_summary(
                model_name=model_name,
                fold_histories=fold_histories,
                fold_metrics_df=fold_metrics_df,
                grad_clip_norm=grad_clip_norm,
            )

            # Estatísticas agregadas de CV (média, desvio-padrão, min, max)
            cv_stats: Dict[str, Dict[str, float]] = {}
            summary_row: Dict[str, Any] = {
                "model": model_name,
                "display_name": get_model_display_name(model_name),
                "num_parameters": num_params,
                "n_splits": n_splits,
                "lr": opt_params["lr"],
                "weight_decay": opt_params["weight_decay"],
            }
            cv_mean_for_comp: Dict[str, float] = {}
            for m_key in METRICS_KEYS:
                vals = fold_metrics_df[m_key].to_numpy(dtype=np.float64)
                m_mean = round(float(np.mean(vals)), 6)
                m_std = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6)
                m_min = round(float(np.min(vals)), 6)
                m_max = round(float(np.max(vals)), 6)
                cv_stats[m_key] = {
                    "mean": m_mean,
                    "std": m_std,
                    "min": m_min,
                    "max": m_max,
                }
                summary_row[f"cv_{m_key}_mean"] = m_mean
                summary_row[f"cv_{m_key}_std"] = m_std
                summary_row[f"cv_{m_key}_min"] = m_min
                summary_row[f"cv_{m_key}_max"] = m_max
                summary_row[f"oof_{m_key}"] = oof_eval["metrics_physical"][m_key]
                cv_mean_for_comp[m_key] = m_mean

            comparison_rows.append({
                "model": model_name,
                "display_name": get_model_display_name(model_name),
                "split": "cv_mean",
                **cv_mean_for_comp,
            })
            comparison_rows.append({
                "model": model_name,
                "display_name": get_model_display_name(model_name),
                "split": "cv_oof",
                **oof_eval["metrics_physical"],
            })

            if test_eval is not None:
                for m_key in METRICS_KEYS:
                    summary_row[f"test_{m_key}"] = test_eval["metrics_physical"][m_key]
                comparison_rows.append({
                    "model": model_name,
                    "display_name": get_model_display_name(model_name),
                    "split": "test",
                    **test_eval["metrics_physical"],
                })

            cv_summary_rows.append(summary_row)

            models_results[model_name] = {
                "display_name": get_model_display_name(model_name),
                "num_parameters": num_params,
                "optimizer_params": opt_params,
                "checkpoint_path": final_ckpt_path,
                "cv_summary": cv_stats,
                "oof": _strip_internal_eval_fields(oof_eval),
                "folds": fold_results_json,
                "test": _strip_internal_eval_fields(test_eval),
            }

        all_folds_df = pd.DataFrame(all_folds_rows)
        cv_summary_df = pd.DataFrame(cv_summary_rows)
        comparison_df = pd.DataFrame(comparison_rows)

        all_folds_df.to_csv(self.output_dir / "cv_folds_metrics_all_models.csv", index=False)
        cv_summary_df.to_csv(self.output_dir / "cv_summary_metrics.csv", index=False)
        comparison_df.to_csv(self.output_dir / "metrics_comparison.csv", index=False)

        evaluator.plot_cv_summary_comparison(cv_summary_df)
        evaluator.plot_cv_folds_evolution(all_folds_df)
        evaluator.plot_models_comparison(comparison_df)

        if val_timestamps is not None and val_y_true is not None and val_preds_by_model:
            evaluator.plot_multi_model_parity(
                timestamps=val_timestamps,
                y_true=val_y_true,
                preds_by_model=val_preds_by_model,
                target_name=cv_splits.target_cols[0],
                split_name="val",
            )

        if test_timestamps is not None and test_y_true is not None and test_preds_by_model:
            evaluator.plot_multi_model_test_zoom(
                timestamps=test_timestamps,
                y_true=test_y_true,
                preds_by_model=test_preds_by_model,
                target_name=cv_splits.target_cols[0],
            )
            evaluator.plot_multi_model_parity(
                timestamps=test_timestamps,
                y_true=test_y_true,
                preds_by_model=test_preds_by_model,
                target_name=cv_splits.target_cols[0],
                split_name="test",
            )

        return {
            "config_path": self.config.get("_config_path"),
            "cv_enabled": True,
            "n_splits": n_splits,
            "device": str(self.device),
            "seed": self.seed,
            "feature_cols": cv_splits.feature_cols,
            "target_cols": cv_splits.target_cols,
            "lookback": lookback,
            "horizon": horizon,
            "cv_leakage_audit": cv_splits.cv_leakage_audit,
            "models": models_results,
        }

    def run(self) -> Dict[str, Any]:
        """Executa todas as etapas do pipeline e retorna o relatório consolidado."""
        set_global_seed(self.seed)

        data_cfg = self.config.get("data", {})
        prep_cfg = self.config.get("preprocessing", {})
        cv_cfg = self.config.get("cv", {})

        loader = CompressorDataLoader(
            csv_path=data_cfg.get("csv_path", "data/compressor.csv"),
            reconstruct_poly_eff_dev=bool(data_cfg.get("reconstruct_poly_eff_dev", True)),
            drop_all_nan_cols=bool(data_cfg.get("drop_all_nan_cols", True)),
        )
        df_raw = loader.load(nrows=data_cfg.get("nrows", None))

        preprocessor = self._build_preprocessor(prep_cfg)
        model_names = self._resolve_model_names()

        cv_enabled = bool(cv_cfg.get("enabled", True))
        if cv_enabled:
            report = self._run_cv(df_raw=df_raw, preprocessor=preprocessor, model_names=model_names)
        else:
            report = self._run_holdout(df_raw=df_raw, preprocessor=preprocessor, model_names=model_names)

        report_path = self.output_dir / "pipeline_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info("Pipeline finalizado com sucesso! Resultados salvos em: %s", self.output_dir)
        return report
