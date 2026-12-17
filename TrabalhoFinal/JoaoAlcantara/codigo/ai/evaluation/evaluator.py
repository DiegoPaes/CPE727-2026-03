"""Avaliação de modelos de séries temporais, métricas na escala física original e exportação pareada PDF + CSV."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from torch.utils.data import DataLoader

from ai.models.factory import get_model_display_name
from ai.training.trainer import TrainingHistory

logger = logging.getLogger(__name__)

METRIC_LABELS: Dict[str, str] = {
    "RMSE": "RMSE",
    "MAE": "MAE",
    "MSE": "MSE",
    "MAPE_pct": "MAPE (%)",
    "sMAPE_pct": "sMAPE (%)",
    "R2": "R²",
}


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calcula métricas clássicas de predição de séries temporais sobre arrays (N, ...):
    MAE, MSE, RMSE, MAPE (%), sMAPE (%) e R².
    """
    yt = y_true.reshape(-1).astype(np.float64)
    yp = y_pred.reshape(-1).astype(np.float64)

    err = yp - yt
    abs_err = np.abs(err)
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_err))

    denom_mape = np.where(np.abs(yt) < 1e-6, np.nan, np.abs(yt))
    mape = float(np.nanmean(abs_err / denom_mape) * 100.0)

    denom_smape = (np.abs(yt) + np.abs(yp)) / 2.0
    denom_smape = np.where(denom_smape < 1e-6, np.nan, denom_smape)
    smape = float(np.nanmean(abs_err / denom_smape) * 100.0)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    return {
        "MAE": round(mae, 6),
        "RMSE": round(rmse, 6),
        "MSE": round(mse, 6),
        "MAPE_pct": round(mape, 4),
        "sMAPE_pct": round(smape, 4),
        "R2": round(r2, 6),
    }


class ModelEvaluator:
    """
    Executa inferência sem vazamento de dados, reverte o escalonamento com o
    target_scaler do treino e salva métricas, predições e gráficos diagnósticos
    em PDF individuais pareados 1-para-1 com CSV contendo os dados exatos plotados.
    """

    def __init__(
        self,
        target_scaler: Optional[StandardScaler | RobustScaler | MinMaxScaler],
        target_cols: List[str],
        base_output_dir: str | Path,
        device: torch.device,
        plot_format: str = "pdf",
    ) -> None:
        self.target_scaler = target_scaler
        self.target_cols = list(target_cols)
        self.base_output_dir = Path(base_output_dir).resolve()
        self.base_output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.plot_format = plot_format.lower().lstrip(".")

    def get_model_output_dir(self, model_name: str) -> Path:
        """Garante um diretório exclusivo para cada modelo (ex.: results/ai/cnn1d_gru/)."""
        model_dir = self.base_output_dir / model_name.lower().strip()
        model_dir.mkdir(parents=True, exist_ok=True)
        return model_dir

    def _save_plot_with_csv(
        self,
        fig: plt.Figure,
        stem_path: Path,
        plot_df: pd.DataFrame,
    ) -> Dict[str, str]:
        """
        Salva a figura em PDF (ou formato configurado) e obrigatoriamente grava um CSV
        de mesmo nome-base contendo os valores exatos usados na plotagem.
        """
        stem_path.parent.mkdir(parents=True, exist_ok=True)
        plot_path = stem_path.with_suffix(f".{self.plot_format}")
        csv_path = stem_path.with_suffix(".csv")
        fig.savefig(plot_path, format=self.plot_format)
        plt.close(fig)
        plot_df.to_csv(csv_path, index=False)
        return {"plot": str(plot_path), "csv": str(csv_path)}

    def _inverse_target(
        self,
        arr_3d: np.ndarray,
        target_scaler_override: Optional[StandardScaler | RobustScaler | MinMaxScaler] = None,
    ) -> np.ndarray:
        """Reverte a normalização de um tensor (N, horizon, n_targets) para a escala física original."""
        scaler = target_scaler_override if target_scaler_override is not None else self.target_scaler
        if scaler is None:
            raise ValueError("Nenhum target_scaler fornecido para reverter a escala física.")
        n_samples, horizon, n_targets = arr_3d.shape
        flat = arr_3d.reshape(-1, n_targets)
        inv_flat = scaler.inverse_transform(flat)
        return inv_flat.reshape(n_samples, horizon, n_targets)

    @torch.no_grad()
    def predict(
        self,
        model: nn.Module,
        loader: DataLoader,
        target_scaler_override: Optional[StandardScaler | RobustScaler | MinMaxScaler] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Retorna (y_true_scaled, y_pred_scaled, y_true_orig, y_pred_orig),
        todos com formato (N, horizon, n_targets).
        """
        model.eval()
        preds_list: List[np.ndarray] = []
        trues_list: List[np.ndarray] = []

        for x_batch, y_batch in loader:
            x_batch = x_batch.to(self.device, non_blocking=True)
            out = model(x_batch).cpu().numpy()
            preds_list.append(out)
            trues_list.append(y_batch.numpy())

        y_pred_scaled = np.concatenate(preds_list, axis=0)
        y_true_scaled = np.concatenate(trues_list, axis=0)

        y_pred_orig = self._inverse_target(y_pred_scaled, target_scaler_override=target_scaler_override)
        y_true_orig = self._inverse_target(y_true_scaled, target_scaler_override=target_scaler_override)
        return y_true_scaled, y_pred_scaled, y_true_orig, y_pred_orig

    def evaluate_split(
        self,
        model: nn.Module,
        model_name: str,
        split_name: str,
        loader: DataLoader,
        save_predictions: bool = True,
        save_plots: bool = True,
        target_scaler_override: Optional[StandardScaler | RobustScaler | MinMaxScaler] = None,
        output_dir: Optional[str | Path] = None,
    ) -> Dict[str, object]:
        """
        Avalia um modelo em uma partição ('val' ou 'test'), calcula métricas na escala
        escalonada e na escala física original, e salva CSV e PDFs diagnósticos pareados com CSV.
        """
        target_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else self.get_model_output_dir(model_name)
        )
        target_dir.mkdir(parents=True, exist_ok=True)

        y_true_sc, y_pred_sc, y_true_phys, y_pred_phys = self.predict(
            model, loader, target_scaler_override=target_scaler_override
        )

        metrics_scaled = compute_regression_metrics(y_true_sc, y_pred_sc)
        metrics_physical = compute_regression_metrics(y_true_phys, y_pred_phys)

        per_target: Dict[str, Dict[str, float]] = {}
        for idx, col in enumerate(self.target_cols):
            per_target[col] = compute_regression_metrics(
                y_true_phys[:, :, idx], y_pred_phys[:, :, idx]
            )

        logger.info(
            "Avaliação [%s | %s] (Escala Física) -> RMSE: %.4f | MAE: %.4f | MAPE: %.2f%% | sMAPE: %.2f%% | R²: %.4f",
            model_name.upper(),
            split_name.upper(),
            metrics_physical["RMSE"],
            metrics_physical["MAE"],
            metrics_physical["MAPE_pct"],
            metrics_physical["sMAPE_pct"],
            metrics_physical["R2"],
        )

        ds = loader.dataset
        timestamps = getattr(ds, "target_timestamps", pd.RangeIndex(len(y_true_phys)))

        pred_df = pd.DataFrame({"timestamp": timestamps})
        for idx, col in enumerate(self.target_cols):
            pred_df[f"{col}_real"] = y_true_phys[:, 0, idx]
            pred_df[f"{col}_pred_{model_name.lower()}"] = y_pred_phys[:, 0, idx]
            pred_df[f"{col}_erro"] = y_pred_phys[:, 0, idx] - y_true_phys[:, 0, idx]

        predictions_csv_path: Optional[str] = None
        if save_predictions:
            csv_out = target_dir / f"predictions_{split_name.lower()}.csv"
            pred_df.to_csv(csv_out, index=False)
            predictions_csv_path = str(csv_out)

        saved_plots: Dict[str, Dict[str, str]] = {}
        if save_plots:
            saved_plots = self.plot_individual_predictions(
                timestamps=timestamps,
                y_true=y_true_phys[:, 0, 0],
                y_pred=y_pred_phys[:, 0, 0],
                target_name=self.target_cols[0],
                model_name=model_name,
                split_name=split_name,
                output_dir=target_dir,
            )

        return {
            "model": model_name,
            "split": split_name,
            "num_windows": int(len(y_true_phys)),
            "metrics_physical": metrics_physical,
            "metrics_scaled": metrics_scaled,
            "per_target_physical": per_target,
            "predictions_csv": predictions_csv_path,
            "plots": saved_plots,
            "_pred_df": pred_df,
            "_timestamps": timestamps,
            "_y_true_first": y_true_phys[:, 0, 0],
            "_y_pred_first": y_pred_phys[:, 0, 0],
        }

    def plot_training_history(
        self,
        history: TrainingHistory,
        output_dir: Optional[str | Path] = None,
        grad_clip_norm: float = 1.0,
    ) -> Dict[str, Dict[str, str]]:
        """
        Salva gráficos individuais em PDF + CSV pareado para o histórico de treinamento:
        1. loss_train_val.pdf + .csv
        2. learning_rate.pdf + .csv
        3. grad_norm.pdf + .csv (quando registrado)
        """
        target_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else self.get_model_output_dir(history.model_name)
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        display_name = get_model_display_name(history.model_name)
        epochs = np.arange(1, len(history.train_loss) + 1)
        saved: Dict[str, Dict[str, str]] = {}

        # 1. Loss Treino vs Validação
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.plot(epochs, history.train_loss, label="Treino (Loss)", color="#1f77b4", linewidth=2.0)
        ax.plot(epochs, history.val_loss, label="Validação (Loss)", color="#d62728", linewidth=2.0)
        if history.best_epoch > 0:
            ax.axvline(
                history.best_epoch,
                color="seagreen",
                linestyle="--",
                linewidth=1.5,
                label=f"Melhor Época ({history.best_epoch})",
            )
        ax.set_title(f"Curva de Perda (Loss) — {display_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Época", fontsize=10)
        ax.set_ylabel("Loss (Escala Normalizada)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        loss_df = pd.DataFrame({
            "epoch": epochs,
            "train_loss": history.train_loss,
            "val_loss": history.val_loss,
            "is_best_epoch": (epochs == history.best_epoch).astype(int),
        })
        saved["loss"] = self._save_plot_with_csv(fig, target_dir / "loss_train_val", loss_df)

        # 2. Learning Rate
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        ax.plot(epochs, history.lr, color="#9467bd", marker="o", markersize=3.5, linewidth=1.5)
        ax.set_yscale("log")
        ax.set_title(f"Evolução da Taxa de Aprendizado (LR) — {display_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Época", fontsize=10)
        ax.set_ylabel("Learning Rate (log)", fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        lr_df = pd.DataFrame({
            "epoch": epochs,
            "learning_rate": history.lr,
        })
        saved["lr"] = self._save_plot_with_csv(fig, target_dir / "learning_rate", lr_df)

        # 3. Norma de Gradiente (pré-clipping)
        if history.grad_norm:
            fig, ax = plt.subplots(figsize=(8.5, 4.2))
            ax.plot(
                epochs,
                history.grad_norm,
                label="Norma L2 Média (Pré-Clipping)",
                color="#2ca02c",
                marker="o",
                markersize=3.2,
                linewidth=1.6,
            )
            if grad_clip_norm > 0.0:
                ax.axhline(
                    grad_clip_norm,
                    color="crimson",
                    linestyle="--",
                    linewidth=1.3,
                    label=f"Limite Gradient Clipping ({grad_clip_norm:.2f})",
                )
            ax.set_title(f"Norma de Gradiente por Época — {display_name}", fontsize=12, fontweight="bold")
            ax.set_xlabel("Época", fontsize=10)
            ax.set_ylabel("Norma L2 do Gradiente", fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            gn_df = pd.DataFrame({
                "epoch": epochs,
                "mean_grad_norm_pre_clip": history.grad_norm,
                "grad_clip_norm": np.full(len(epochs), float(grad_clip_norm)),
            })
            saved["grad_norm"] = self._save_plot_with_csv(fig, target_dir / "grad_norm", gn_df)

        return saved

    def plot_parity(
        self,
        timestamps: pd.Index,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_name: str,
        model_name: str,
        split_name: str,
        output_dir: Optional[str | Path] = None,
    ) -> Dict[str, str]:
        """
        Gera gráfico de paridade 1:1 com reta de ajuste linear por mínimos quadrados
        (y_pred = a * y_true + b), exibindo os coeficientes angular (a) e linear (b),
        e salva PDF + CSV pareado.
        """
        target_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else self.get_model_output_dir(model_name)
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        s_name = split_name.lower().strip()
        display_name = get_model_display_name(model_name)

        yt_arr = np.asarray(y_true, dtype=np.float64)
        yp_arr = np.asarray(y_pred, dtype=np.float64)
        if len(yt_arr) >= 2 and np.std(yt_arr) > 1e-12:
            slope, intercept = np.polyfit(yt_arr, yp_arr, 1)
            slope, intercept = float(slope), float(intercept)
        else:
            slope, intercept = 1.0, 0.0

        fig, ax = plt.subplots(figsize=(6.5, 6.0))
        ax.scatter(yt_arr, yp_arr, s=8, alpha=0.35, color="#2b8cbe", edgecolors="none")

        v_min = float(min(np.min(yt_arr), np.min(yp_arr)))
        v_max = float(max(np.max(yt_arr), np.max(yp_arr)))
        line_x = np.array([v_min, v_max], dtype=np.float64)
        line_y = slope * line_x + intercept

        sign = "+" if intercept >= 0.0 else "-"
        ax.plot([v_min, v_max], [v_min, v_max], "k--", linewidth=1.5, label="Paridade Ideal (1:1)")
        ax.plot(
            line_x,
            line_y,
            color="#d62728",
            linewidth=1.8,
            label=f"Ajuste Linear: y = {slope:.4f}x {sign} {abs(intercept):.4f}",
        )

        ax.text(
            0.97,
            0.04,
            f"Coef. angular (a): {slope:.4f}\nCoef. linear (b): {intercept:.4f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
        )

        ax.set_title(f"Paridade Real vs. Predito — {display_name} ({split_name.upper()})", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Real ({target_name})", fontsize=10)
        ax.set_ylabel(f"Predito ({target_name})", fontsize=10)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        linear_fit = slope * yt_arr + intercept
        parity_df = pd.DataFrame({
            "timestamp": timestamps,
            "y_true": yt_arr,
            "y_pred": yp_arr,
            "ideal_parity": yt_arr,
            "linear_fit": linear_fit,
            "slope_a": np.full(len(yt_arr), slope, dtype=np.float64),
            "intercept_b": np.full(len(yt_arr), intercept, dtype=np.float64),
        })
        return self._save_plot_with_csv(fig, target_dir / f"parity_{s_name}", parity_df)

    def plot_individual_predictions(
        self,
        timestamps: pd.Index,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_name: str,
        model_name: str,
        split_name: str,
        output_dir: Optional[str | Path] = None,
        fold_series: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, str]]:
        """
        Gera e salva em PDF individual pareado 1:1 com CSV:
        1. series_{split}.pdf + .csv
        2. zoom_{split}.pdf + .csv
        3. parity_{split}.pdf + .csv
        4. residuals_{split}.pdf + .csv
        """
        target_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else self.get_model_output_dir(model_name)
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        s_name = split_name.lower().strip()
        display_name = get_model_display_name(model_name)
        saved: Dict[str, Dict[str, str]] = {}

        # Fronteiras entre folds (para OOF)
        fold_boundaries: List[object] = []
        if fold_series is not None and len(fold_series) == len(timestamps):
            change_idx = np.where(fold_series[1:] != fold_series[:-1])[0] + 1
            fold_boundaries = [timestamps[i] for i in change_idx]

        # 1. Série Temporal Completa
        fig, ax = plt.subplots(figsize=(10.5, 4.5))
        ax.plot(timestamps, y_true, label="Valor Real", color="#1f77b4", linewidth=1.0, alpha=0.85)
        ax.plot(timestamps, y_pred, label=f"Predito ({display_name})", color="#ff7f0e", linewidth=1.0, alpha=0.85)
        for idx_b, ts_b in enumerate(fold_boundaries):
            ax.axvline(
                ts_b,
                color="gray",
                linestyle=":",
                linewidth=1.0,
                alpha=0.7,
                label="Fronteira de Fold CV" if idx_b == 0 else None,
            )
        ax.set_title(f"Série Temporal — {display_name} ({split_name.upper()}) | {target_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Timestamp", fontsize=10)
        ax.set_ylabel(target_name, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        series_dict: Dict[str, object] = {
            "timestamp": timestamps,
            "y_true": y_true,
            "y_pred": y_pred,
        }
        if fold_series is not None and len(fold_series) == len(timestamps):
            series_dict["fold"] = fold_series
        saved["series"] = self._save_plot_with_csv(
            fig, target_dir / f"series_{s_name}", pd.DataFrame(series_dict)
        )

        # 2. Zoom Detalhado
        n_zoom = min(250, len(y_true))
        fig, ax = plt.subplots(figsize=(10.5, 4.5))
        ax.plot(timestamps[:n_zoom], y_true[:n_zoom], label="Valor Real", color="#1f77b4", linewidth=1.8, marker="o", markersize=2.5)
        ax.plot(
            timestamps[:n_zoom],
            y_pred[:n_zoom],
            label=f"Predito ({display_name})",
            color="#d62728",
            linestyle="--",
            linewidth=1.8,
            marker="x",
            markersize=3.0,
        )
        ax.set_title(f"Zoom Detalhado ({n_zoom} passos) — {display_name} ({split_name.upper()})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Timestamp", fontsize=10)
        ax.set_ylabel(target_name, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        zoom_df = pd.DataFrame({
            "step": np.arange(n_zoom),
            "timestamp": timestamps[:n_zoom],
            "y_true": y_true[:n_zoom],
            "y_pred": y_pred[:n_zoom],
        })
        saved["zoom"] = self._save_plot_with_csv(fig, target_dir / f"zoom_{s_name}", zoom_df)

        # 3. Dispersão de Paridade 1:1 com Ajuste Linear
        saved["parity"] = self.plot_parity(
            timestamps=timestamps,
            y_true=y_true,
            y_pred=y_pred,
            target_name=target_name,
            model_name=model_name,
            split_name=split_name,
            output_dir=target_dir,
        )

        # 4. Erros Residuais
        residuals = y_pred - y_true
        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        ax.plot(timestamps, residuals, color="#555555", linewidth=0.9, alpha=0.8)
        ax.axhline(0, color="crimson", linestyle="--", linewidth=1.2)
        for ts_b in fold_boundaries:
            ax.axvline(ts_b, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.set_title(f"Resíduos (Predito - Real) — {display_name} ({split_name.upper()})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Timestamp", fontsize=10)
        ax.set_ylabel("Erro Residual", fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        res_dict: Dict[str, object] = {
            "timestamp": timestamps,
            "y_true": y_true,
            "y_pred": y_pred,
            "residual": residuals,
        }
        if fold_series is not None and len(fold_series) == len(timestamps):
            res_dict["fold"] = fold_series
        saved["residuals"] = self._save_plot_with_csv(
            fig, target_dir / f"residuals_{s_name}", pd.DataFrame(res_dict)
        )

        return saved

    def evaluate_oof_predictions(
        self,
        model_name: str,
        oof_df: pd.DataFrame,
    ) -> Dict[str, object]:
        """
        Consolida e avalia as predições Out-Of-Fold (OOF) de todos os folds de CV
        na escala física original, salvando CSV completo e PDFs+CSVs diagnósticos.
        """
        model_dir = self.get_model_output_dir(model_name)
        target_col = self.target_cols[0]
        pred_col = f"{target_col}_pred_{model_name.lower()}"
        real_col = f"{target_col}_real"

        oof_csv = model_dir / "predictions_cv_oof.csv"
        oof_df.to_csv(oof_csv, index=False)

        y_true = oof_df[real_col].to_numpy(dtype=np.float64)
        y_pred = oof_df[pred_col].to_numpy(dtype=np.float64)
        metrics_oof = compute_regression_metrics(y_true, y_pred)

        timestamps = pd.to_datetime(oof_df["timestamp"]) if "timestamp" in oof_df.columns else pd.RangeIndex(len(oof_df))
        fold_series = oof_df["fold"].to_numpy() if "fold" in oof_df.columns else None

        saved_plots = self.plot_individual_predictions(
            timestamps=pd.Index(timestamps),
            y_true=y_true,
            y_pred=y_pred,
            target_name=target_col,
            model_name=model_name,
            split_name="cv_oof",
            output_dir=model_dir,
            fold_series=fold_series,
        )

        logger.info(
            "Avaliação [%s | OOF-CV] (Escala Física) -> RMSE: %.4f | MAE: %.4f | MAPE: %.2f%% | sMAPE: %.2f%% | R²: %.4f",
            model_name.upper(),
            metrics_oof["RMSE"],
            metrics_oof["MAE"],
            metrics_oof["MAPE_pct"],
            metrics_oof["sMAPE_pct"],
            metrics_oof["R2"],
        )

        return {
            "model": model_name,
            "split": "cv_oof",
            "num_windows": int(len(oof_df)),
            "metrics_physical": metrics_oof,
            "predictions_csv": str(oof_csv),
            "plots": saved_plots,
        }

    def plot_model_cv_summary(
        self,
        model_name: str,
        fold_histories: List[TrainingHistory],
        fold_metrics_df: pd.DataFrame,
        grad_clip_norm: float = 1.0,
    ) -> Dict[str, Dict[str, str]]:
        """
        Gera gráficos consolidados por modelo ao longo de todos os folds da Validação Cruzada:
        - cv_loss_train_val.pdf + .csv
        - cv_learning_rate.pdf + .csv
        - cv_grad_norm.pdf + .csv
        - cv_fold_rmse_mae.pdf + .csv
        Também salva `training_history_all_folds.csv` e `cv_folds_metrics.csv`.
        """
        model_dir = self.get_model_output_dir(model_name)
        display_name = get_model_display_name(model_name)
        saved: Dict[str, Dict[str, str]] = {}

        # Consolidar histórico de treinamento de todos os folds
        hist_rows: List[Dict[str, object]] = []
        for f_idx, hist in enumerate(fold_histories, start=1):
            for ep_idx in range(len(hist.train_loss)):
                hist_rows.append({
                    "model": model_name,
                    "fold": f_idx,
                    "epoch": ep_idx + 1,
                    "train_loss": hist.train_loss[ep_idx],
                    "val_loss": hist.val_loss[ep_idx],
                    "learning_rate": hist.lr[ep_idx],
                    "mean_grad_norm_pre_clip": hist.grad_norm[ep_idx] if ep_idx < len(hist.grad_norm) else np.nan,
                    "is_best_epoch": int((ep_idx + 1) == hist.best_epoch),
                    "epoch_time_sec": hist.epoch_time_sec[ep_idx] if ep_idx < len(hist.epoch_time_sec) else np.nan,
                })
        hist_df = pd.DataFrame(hist_rows)
        hist_df.to_csv(model_dir / "training_history_all_folds.csv", index=False)
        fold_metrics_df.to_csv(model_dir / "cv_folds_metrics.csv", index=False)

        cmap = plt.get_cmap("tab10")

        # 1. CV Loss (Treino vs Validação) por Fold
        fig, ax = plt.subplots(figsize=(9.5, 5.0))
        for f_idx, hist in enumerate(fold_histories, start=1):
            ep = np.arange(1, len(hist.train_loss) + 1)
            c = cmap((f_idx - 1) % 10)
            ax.plot(ep, hist.train_loss, color=c, linestyle="--", linewidth=1.2, alpha=0.65, label=f"Fold {f_idx} Treino")
            ax.plot(ep, hist.val_loss, color=c, linestyle="-", linewidth=2.0, label=f"Fold {f_idx} Val")
        ax.set_title(f"Curvas de Perda por Fold (TimeSeriesSplit) — {display_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Época", fontsize=10)
        ax.set_ylabel("Loss (Escala Normalizada)", fontsize=10)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        saved["cv_loss"] = self._save_plot_with_csv(
            fig,
            model_dir / "cv_loss_train_val",
            hist_df[["fold", "epoch", "train_loss", "val_loss", "is_best_epoch"]],
        )

        # 2. CV Learning Rate por Fold
        fig, ax = plt.subplots(figsize=(9.0, 4.5))
        for f_idx, hist in enumerate(fold_histories, start=1):
            ep = np.arange(1, len(hist.lr) + 1)
            c = cmap((f_idx - 1) % 10)
            ax.plot(ep, hist.lr, color=c, marker="o", markersize=3.0, linewidth=1.6, label=f"Fold {f_idx}")
        ax.set_yscale("log")
        ax.set_title(f"Evolução do Learning Rate por Fold — {display_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Época", fontsize=10)
        ax.set_ylabel("Learning Rate (log)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        saved["cv_lr"] = self._save_plot_with_csv(
            fig,
            model_dir / "cv_learning_rate",
            hist_df[["fold", "epoch", "learning_rate"]],
        )

        # 3. CV Grad Norm por Fold
        fig, ax = plt.subplots(figsize=(9.0, 4.5))
        for f_idx, hist in enumerate(fold_histories, start=1):
            if hist.grad_norm:
                ep = np.arange(1, len(hist.grad_norm) + 1)
                c = cmap((f_idx - 1) % 10)
                ax.plot(ep, hist.grad_norm, color=c, marker="o", markersize=2.8, linewidth=1.5, label=f"Fold {f_idx}")
        if grad_clip_norm > 0.0:
            ax.axhline(grad_clip_norm, color="crimson", linestyle="--", linewidth=1.3, label=f"Clip ({grad_clip_norm:.2f})")
        ax.set_title(f"Norma de Gradiente Pré-Clipping por Fold — {display_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Época", fontsize=10)
        ax.set_ylabel("Norma L2 Média", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        gn_plot_df = hist_df[["fold", "epoch", "mean_grad_norm_pre_clip"]].copy()
        gn_plot_df["grad_clip_norm"] = float(grad_clip_norm)
        saved["cv_grad_norm"] = self._save_plot_with_csv(
            fig,
            model_dir / "cv_grad_norm",
            gn_plot_df,
        )

        # 4. RMSE e MAE por Fold
        folds_x = fold_metrics_df["fold"].to_numpy()
        rmse_vals = fold_metrics_df["RMSE"].to_numpy()
        mae_vals = fold_metrics_df["MAE"].to_numpy()
        x = np.arange(len(folds_x))
        width = 0.36

        fig, ax = plt.subplots(figsize=(8.8, 4.6))
        bars1 = ax.bar(x - width / 2, rmse_vals, width, label="RMSE", color="#1f77b4", alpha=0.88)
        bars2 = ax.bar(x + width / 2, mae_vals, width, label="MAE", color="#ff7f0e", alpha=0.88)
        mean_rmse = float(np.mean(rmse_vals))
        mean_mae = float(np.mean(mae_vals))
        ax.axhline(mean_rmse, color="#1f77b4", linestyle="--", linewidth=1.3, label=f"Média RMSE ({mean_rmse:.4f})")
        ax.axhline(mean_mae, color="#ff7f0e", linestyle="--", linewidth=1.3, label=f"Média MAE ({mean_mae:.4f})")
        for bar in list(bars1) + list(bars2):
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Fold {int(f)}" for f in folds_x], fontsize=9, fontweight="bold")
        ax.set_title(f"Desempenho por Fold (Escala Física) — {display_name}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Erro (% Eficiência)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()

        fold_rmse_mae_df = fold_metrics_df[["fold", "RMSE", "MAE", "MAPE_pct", "sMAPE_pct", "R2"]].copy()
        fold_rmse_mae_df["mean_RMSE"] = mean_rmse
        fold_rmse_mae_df["mean_MAE"] = mean_mae
        saved["cv_fold_rmse_mae"] = self._save_plot_with_csv(
            fig,
            model_dir / "cv_fold_rmse_mae",
            fold_rmse_mae_df,
        )

        return saved

    def plot_timeseries_split_diagram(self, splits_info_df: pd.DataFrame) -> Dict[str, str]:
        """
        Gera diagrama visual dos folds do TimeSeriesSplit (Treino em expansão, Gap e Validação)
        junto à janela final cega de Teste Holdout, pareado com CSV.
        """
        fig, ax = plt.subplots(figsize=(11.0, max(4.2, 0.85 * len(splits_info_df) + 1.8)))
        n_folds = len(splits_info_df)

        for idx, row in splits_info_df.iterrows():
            y_pos = n_folds - idx
            tr_start = mdates.date2num(pd.to_datetime(row["train_start"]))
            tr_end = mdates.date2num(pd.to_datetime(row["train_end"]))
            va_start = mdates.date2num(pd.to_datetime(row["val_start"]))
            va_end = mdates.date2num(pd.to_datetime(row["val_end"]))

            ax.barh(
                y_pos,
                max(0.1, tr_end - tr_start),
                left=tr_start,
                height=0.55,
                color="#1f77b4",
                alpha=0.85,
                label="Treino (Fit Scaler + Pesos)" if idx == 0 else None,
            )
            ax.barh(
                y_pos,
                max(0.1, va_end - va_start),
                left=va_start,
                height=0.55,
                color="#ff7f0e",
                alpha=0.88,
                label="Validação (TimeSeriesSplit)" if idx == 0 else None,
            )

        # Barra do Teste Holdout (se existir no último fold)
        last_row = splits_info_df.iloc[-1]
        has_test = pd.notna(last_row.get("test_start")) and pd.notna(last_row.get("test_end"))
        if has_test:
            te_start = mdates.date2num(pd.to_datetime(last_row["test_start"]))
            te_end = mdates.date2num(pd.to_datetime(last_row["test_end"]))
            ax.barh(
                0,
                max(0.1, te_end - te_start),
                left=te_start,
                height=0.55,
                color="#2ca02c",
                alpha=0.88,
                label="Teste Holdout (Cego)",
            )
            y_ticks = [n_folds - i for i in range(n_folds)] + [0]
            y_labels = [f"Fold {int(r['fold'])}" for _, r in splits_info_df.iterrows()] + ["Teste Holdout"]
        else:
            y_ticks = [n_folds - i for i in range(n_folds)]
            y_labels = [f"Fold {int(r['fold'])}" for _, r in splits_info_df.iterrows()]

        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.autofmt_xdate()
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels, fontsize=9, fontweight="bold")
        ax.set_title("Esquema de Validação Cruzada Temporal (TimeSeriesSplit) + Teste Holdout", fontsize=12, fontweight="bold")
        ax.set_xlabel("Linha do Tempo (Escala Real)", fontsize=10)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()

        return self._save_plot_with_csv(
            fig,
            self.base_output_dir / "timeseries_split_diagram",
            splits_info_df,
        )

    def plot_models_comparison(self, comparison_df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
        """
        Salva gráficos individuais em PDF + CSV pareado para cada métrica comparativa:
        RMSE, MAE, MAPE_pct, sMAPE_pct e R2.
        """
        if comparison_df.empty:
            return {}

        saved: Dict[str, Dict[str, str]] = {}
        metrics_to_plot = [m for m in ["RMSE", "MAE", "MAPE_pct", "sMAPE_pct", "R2"] if m in comparison_df.columns]
        models = list(dict.fromkeys(comparison_df["model"].tolist()))
        splits = list(dict.fromkeys(comparison_df["split"].tolist()))

        for metric in metrics_to_plot:
            fig, ax = plt.subplots(figsize=(9.0, 4.8))
            x = np.arange(len(models))
            width = min(0.36, 0.72 / max(1, len(splits)))

            csv_rows: List[Dict[str, object]] = []
            for i, sp in enumerate(splits):
                sub = comparison_df[comparison_df["split"] == sp].set_index("model")
                vals = [float(sub.loc[m, metric]) if m in sub.index else np.nan for m in models]
                offset = (i - (len(splits) - 1) / 2) * width
                bars = ax.bar(x + offset, np.nan_to_num(vals, nan=0.0), width, label=sp.upper(), alpha=0.88)
                for m_name, val, b in zip(models, vals, bars):
                    csv_rows.append({
                        "model": m_name,
                        "display_name": get_model_display_name(m_name),
                        "split": sp,
                        "metric": metric,
                        "value": val,
                    })
                    h = b.get_height()
                    if np.isfinite(val):
                        ax.annotate(
                            f"{val:.4f}",
                            (b.get_x() + b.get_width() / 2, h),
                            ha="center",
                            va="bottom",
                            fontsize=7.5,
                        )

            ax.set_xticks(x)
            ax.set_xticklabels([get_model_display_name(m) for m in models], fontsize=8.5, fontweight="bold", rotation=10)
            m_label = METRIC_LABELS.get(metric, metric)
            ax.set_title(f"Comparativo de Desempenho — {m_label} (Escala Física Original)", fontsize=11, fontweight="bold")
            ax.set_ylabel(m_label, fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(True, axis="y", alpha=0.3)
            plt.tight_layout()

            saved[metric.lower()] = self._save_plot_with_csv(
                fig,
                self.base_output_dir / f"comparison_{metric.lower()}",
                pd.DataFrame(csv_rows),
            )

        return saved

    def plot_cv_summary_comparison(self, cv_summary_df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
        """
        Plota comparação consolidada dos modelos com Média ± Desvio-Padrão da CV
        e resultado no Teste Holdout para RMSE, MAE, MAPE_pct, sMAPE_pct e R2 (PDF + CSV).
        """
        if cv_summary_df.empty:
            return {}

        saved: Dict[str, Dict[str, str]] = {}
        models = cv_summary_df["model"].tolist()
        x = np.arange(len(models))
        has_test = all(f"test_{m}" in cv_summary_df.columns for m in ["RMSE", "MAE"])

        for metric in ["RMSE", "MAE", "MAPE_pct", "sMAPE_pct", "R2"]:
            mean_col = f"cv_{metric}_mean"
            std_col = f"cv_{metric}_std"
            test_col = f"test_{metric}"
            if mean_col not in cv_summary_df.columns:
                continue

            cv_means = cv_summary_df[mean_col].to_numpy(dtype=np.float64)
            cv_stds = cv_summary_df[std_col].to_numpy(dtype=np.float64) if std_col in cv_summary_df.columns else np.zeros_like(cv_means)
            show_test = has_test and test_col in cv_summary_df.columns and cv_summary_df[test_col].notna().all()

            fig, ax = plt.subplots(figsize=(9.5, 5.0))
            width = 0.36 if show_test else 0.52

            if show_test:
                test_vals = cv_summary_df[test_col].to_numpy(dtype=np.float64)
                b_cv = ax.bar(
                    x - width / 2,
                    cv_means,
                    width,
                    yerr=cv_stds,
                    capsize=4,
                    label="CV TimeSeriesSplit (Média ± DP)",
                    color="#1f77b4",
                    alpha=0.88,
                )
                b_te = ax.bar(
                    x + width / 2,
                    test_vals,
                    width,
                    label="Teste Holdout",
                    color="#2ca02c",
                    alpha=0.88,
                )
                for b, m_val, s_val in zip(b_cv, cv_means, cv_stds):
                    ax.annotate(
                        f"{m_val:.3f}±{s_val:.3f}",
                        (b.get_x() + b.get_width() / 2, max(0.0, m_val) + s_val),
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )
                for b, t_val in zip(b_te, test_vals):
                    ax.annotate(
                        f"{t_val:.3f}",
                        (b.get_x() + b.get_width() / 2, max(0.0, t_val)),
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )
            else:
                b_cv = ax.bar(
                    x,
                    cv_means,
                    width,
                    yerr=cv_stds,
                    capsize=4,
                    label="CV TimeSeriesSplit (Média ± DP)",
                    color="#1f77b4",
                    alpha=0.88,
                )
                for b, m_val, s_val in zip(b_cv, cv_means, cv_stds):
                    ax.annotate(
                        f"{m_val:.3f}±{s_val:.3f}",
                        (b.get_x() + b.get_width() / 2, max(0.0, m_val) + s_val),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )

            ax.set_xticks(x)
            ax.set_xticklabels([get_model_display_name(m) for m in models], fontsize=8.5, fontweight="bold", rotation=10)
            m_label = METRIC_LABELS.get(metric, metric)
            ax.set_title(f"Comparativo CV (Média ± DP) vs Teste — {m_label}", fontsize=11, fontweight="bold")
            ax.set_ylabel(m_label, fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(True, axis="y", alpha=0.3)
            plt.tight_layout()

            cols_to_export = ["model", mean_col, std_col]
            if f"cv_{metric}_min" in cv_summary_df.columns:
                cols_to_export.append(f"cv_{metric}_min")
            if f"cv_{metric}_max" in cv_summary_df.columns:
                cols_to_export.append(f"cv_{metric}_max")
            if f"oof_{metric}" in cv_summary_df.columns:
                cols_to_export.append(f"oof_{metric}")
            if show_test:
                cols_to_export.append(test_col)

            out_df = cv_summary_df[[c for c in cols_to_export if c in cv_summary_df.columns]].copy()
            out_df.insert(1, "display_name", [get_model_display_name(m) for m in models])
            saved[metric.lower()] = self._save_plot_with_csv(
                fig,
                self.base_output_dir / f"comparison_cv_{metric.lower()}",
                out_df,
            )

        return saved

    def plot_cv_folds_evolution(self, all_folds_df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
        """
        Plota a evolução de cada métrica do Fold 1 ao Fold K para todos os modelos (PDF + CSV wide).
        """
        if all_folds_df.empty:
            return {}

        saved: Dict[str, Dict[str, str]] = {}
        models = list(dict.fromkeys(all_folds_df["model"].tolist()))
        folds = sorted(all_folds_df["fold"].unique().tolist())

        for metric in ["RMSE", "MAE", "MAPE_pct", "sMAPE_pct", "R2"]:
            if metric not in all_folds_df.columns:
                continue

            fig, ax = plt.subplots(figsize=(9.0, 4.8))
            wide_df = pd.DataFrame({"fold": folds})

            for model_name in models:
                sub = all_folds_df[all_folds_df["model"] == model_name].sort_values("fold")
                ax.plot(
                    sub["fold"],
                    sub[metric],
                    marker="o",
                    linewidth=2.0,
                    markersize=5.0,
                    label=get_model_display_name(model_name),
                )
                sub_map = dict(zip(sub["fold"], sub[metric]))
                wide_df[model_name] = [sub_map.get(f, np.nan) for f in folds]

            ax.set_xticks(folds)
            ax.set_xticklabels([f"Fold {int(f)}" for f in folds], fontsize=9, fontweight="bold")
            m_label = METRIC_LABELS.get(metric, metric)
            ax.set_title(f"Evolução por Fold (TimeSeriesSplit) — {m_label}", fontsize=11, fontweight="bold")
            ax.set_ylabel(m_label, fontsize=10)
            ax.legend(fontsize=8.5)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            saved[metric.lower()] = self._save_plot_with_csv(
                fig,
                self.base_output_dir / f"cv_folds_evolution_{metric.lower()}",
                wide_df,
            )

        return saved

    def plot_multi_model_test_zoom(
        self,
        timestamps: pd.Index,
        y_true: np.ndarray,
        preds_by_model: Dict[str, np.ndarray],
        target_name: str,
        n_zoom: int = 200,
    ) -> Dict[str, str]:
        """
        Sobreposição visual dos primeiros `n_zoom` passos do Teste Holdout comparando
        o Valor Real com todos os modelos treinados (PDF + CSV).
        """
        n = min(int(n_zoom), len(y_true))
        ts_zoom = timestamps[:n]
        yt_zoom = y_true[:n]

        fig, ax = plt.subplots(figsize=(11.5, 5.0))
        ax.plot(ts_zoom, yt_zoom, label="Valor Real", color="black", linewidth=2.0, alpha=0.9)

        export_dict: Dict[str, object] = {
            "step": np.arange(n),
            "timestamp": ts_zoom,
            f"{target_name}_real": yt_zoom,
        }

        for model_name, y_pred in preds_by_model.items():
            yp_zoom = y_pred[:n]
            ax.plot(
                ts_zoom,
                yp_zoom,
                linewidth=1.5,
                linestyle="--",
                alpha=0.85,
                label=get_model_display_name(model_name),
            )
            export_dict[f"{target_name}_pred_{model_name}"] = yp_zoom

        ax.set_title(f"Comparativo Multi-Modelo no Teste Holdout ({n} passos) | {target_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Timestamp", fontsize=10)
        ax.set_ylabel(target_name, fontsize=10)
        ax.legend(fontsize=8.5)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        return self._save_plot_with_csv(
            fig,
            self.base_output_dir / "comparison_test_zoom_all_models",
            pd.DataFrame(export_dict),
        )

    def plot_multi_model_parity(
        self,
        timestamps: pd.Index,
        y_true: np.ndarray,
        preds_by_model: Dict[str, np.ndarray],
        target_name: str,
        split_name: str = "val",
    ) -> Dict[str, str]:
        """
        Plota em um único gráfico de paridade (Real vs. Predito) todos os modelos
        com cores distintas e suas respectivas retas de ajuste linear (y = ax + b),
        salvando PDF + CSV pareado.
        """
        if not preds_by_model:
            return {}

        s_name = split_name.lower().strip()
        yt_arr = np.asarray(y_true, dtype=np.float64)

        model_colors: Dict[str, str] = {
            "mlp_baseline": "#1f77b4",
            "gru_standard": "#2ca02c",
            "gru_regularized": "#ff7f0e",
            "cnn1d_gru": "#d62728",
        }
        cmap = plt.get_cmap("tab10")

        v_min = float(np.min(yt_arr))
        v_max = float(np.max(yt_arr))
        for y_pred in preds_by_model.values():
            yp_tmp = np.asarray(y_pred, dtype=np.float64)
            v_min = min(v_min, float(np.min(yp_tmp)))
            v_max = max(v_max, float(np.max(yp_tmp)))

        fig, ax = plt.subplots(figsize=(8.0, 6.8))
        line_x = np.array([v_min, v_max], dtype=np.float64)

        # Pontos de dispersão (sem duplicar na legenda)
        for idx, (model_name, y_pred) in enumerate(preds_by_model.items()):
            color = model_colors.get(model_name.lower().strip(), cmap(idx % 10))
            yp_arr = np.asarray(y_pred, dtype=np.float64)
            ax.scatter(yt_arr, yp_arr, s=6, alpha=0.14, color=color, edgecolors="none")

        # Paridade ideal 1:1
        ax.plot([v_min, v_max], [v_min, v_max], "k--", linewidth=1.5, zorder=4, label="Paridade Ideal (1:1)")

        export_dict: Dict[str, object] = {
            "timestamp": timestamps,
            "y_true": yt_arr,
            "ideal_parity": yt_arr,
        }

        # Retas de ajuste linear de cada modelo
        for idx, (model_name, y_pred) in enumerate(preds_by_model.items()):
            color = model_colors.get(model_name.lower().strip(), cmap(idx % 10))
            yp_arr = np.asarray(y_pred, dtype=np.float64)
            if len(yt_arr) >= 2 and np.std(yt_arr) > 1e-12:
                slope, intercept = np.polyfit(yt_arr, yp_arr, 1)
                slope, intercept = float(slope), float(intercept)
            else:
                slope, intercept = 1.0, 0.0

            line_y = slope * line_x + intercept
            sign = "+" if intercept >= 0.0 else "-"
            ax.plot(
                line_x,
                line_y,
                color=color,
                linewidth=2.1,
                zorder=5,
                label=f"{get_model_display_name(model_name)}: y = {slope:.4f}x {sign} {abs(intercept):.4f}",
            )

            m_key = model_name.lower().strip()
            export_dict[f"{m_key}_y_pred"] = yp_arr
            export_dict[f"{m_key}_linear_fit"] = slope * yt_arr + intercept
            export_dict[f"{m_key}_slope_a"] = np.full(len(yt_arr), slope, dtype=np.float64)
            export_dict[f"{m_key}_intercept_b"] = np.full(len(yt_arr), intercept, dtype=np.float64)

        ax.set_title(
            f"Comparativo de Paridade Real vs. Predito — Todos os Modelos ({split_name.upper()})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel(f"Real ({target_name})", fontsize=10)
        ax.set_ylabel(f"Predito ({target_name})", fontsize=10)
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        return self._save_plot_with_csv(
            fig,
            self.base_output_dir / f"comparison_parity_{s_name}",
            pd.DataFrame(export_dict),
        )
