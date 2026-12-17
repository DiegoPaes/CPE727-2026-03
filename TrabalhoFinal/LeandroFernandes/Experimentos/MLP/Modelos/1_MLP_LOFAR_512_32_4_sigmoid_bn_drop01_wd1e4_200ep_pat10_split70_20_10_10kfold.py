# -*- coding: utf-8 -*-
"""
MLP (512 > 32 > 4) com ativações SIGMOID (oculta e saída) para LOFAR
com Validação Cruzada 10-Fold Estratificada Global (70% treino / 20% validação / 10% teste):
- Lê todos os arquivos LOFAR_<classe>_<1..10>.csv para classes A, B, C, D
- Divide as amostras em 10 partições estratificadas disjuntas (seed=42) e rotaciona:
  1 partição (10%) teste, 2 partições (20%) validação e 7 partições (70%) treino
- StandardScaler ajustado exclusivamente no treino de cada fold
- Até 200 épocas por fold com Early Stopping (patience = 10) e restauração dos melhores pesos
- Ativações: Sigmoid na camada oculta (32) e Sigmoid na camada de saída (4)
- Perda: BCELoss com alvos one-hot (compatível com saída Sigmoid)
- Regularizações: StandardScaler + BatchNorm1d(32) + Dropout(0.1) + Weight Decay (1e-4)
- Figuras em padrão IEEE meia coluna (3.5 in): PNG 600 DPI + PDF vetorial (TrueType 42)
- Salvamento científico: checkpoints autocontidos (.pth) por fold + melhor_modelo_deploy.pth
  + pesos por camada (.pth e .npy) do melhor fold + dados_avaliacao_10kfold.npz
"""

import copy
import gc
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.preprocessing as sk_proc
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# 0. CONFIGURAÇÃO GLOBAL DE ESTILO IEEE (MEIA COLUNA / ALTA RESOLUÇÃO)
# ==============================================================================
IEEE_COL_WIDTH = 3.5  # Largura oficial de 1 coluna IEEEtran (polegadas)
EXPORT_DPI = 600      # Alta resolução para rasterização (PNG)
SALVAR_PDF_VETORIAL = True
INCLUIR_TITULO_FIGURAS = False  # No IEEE o título vai no \caption{}; mude para True se quiser na imagem
USAR_VIRGULA_DECIMAL = True     # Padrão ABNT/COPPE em português


def configurar_estilo_ieee() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "lines.linewidth": 1.45,
            "pdf.fonttype": 42,   # Embute fonte TrueType (compatível com IEEE PDF eXpress)
            "ps.fonttype": 42,
            "savefig.dpi": EXPORT_DPI,
        }
    )


def fmt_num(valor: float, casas: int = 2) -> str:
    texto = f"{valor:.{casas}f}"
    return texto.replace(".", ",") if USAR_VIRGULA_DECIMAL else texto


def formatar_tempo_hms(segundos: float) -> str:
    total_s = int(round(segundos))
    h, resto = divmod(total_s, 3600)
    m, s = divmod(resto, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def salvar_figura_ieee(fig: plt.Figure, caminho_png: Path) -> None:
    fig.savefig(
        caminho_png,
        dpi=EXPORT_DPI,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )
    if SALVAR_PDF_VETORIAL:
        fig.savefig(
            caminho_png.with_suffix(".pdf"),
            bbox_inches="tight",
            pad_inches=0.03,
            facecolor="white",
        )
    plt.close(fig)


# ==============================================================================
# 1. DEFINIÇÃO DA REDE NEURAL EM PYTORCH (512 > 32 > 4, TODAS SIGMOIDS)
# ==============================================================================
class CompactRegSigmoidMLP(nn.Module):
    def __init__(
        self,
        input_size: int = 512,
        hidden_size: int = 32,
        output_size: int = 4,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.act1 = nn.Sigmoid()
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.act2 = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act1(x)      # Sigmoid na camada oculta (32)
        x = self.dropout(x)   # Dropout leve apenas na camada oculta de 32
        x = self.fc2(x)
        x = self.act2(x)      # Sigmoid na camada de saída (4)
        return x


# ==============================================================================
# 2. LEITURA DE TODOS OS ARQUIVOS LOFAR (A..D, 1..10)
# ==============================================================================
def carregar_todos_lofar(
    base_lofar_dir: Path,
    classes: list[str],
    file_ids: list[int],
) -> pd.DataFrame:
    dfs = []
    for class_id in classes:
        for fid in file_ids:
            caminho = base_lofar_dir / class_id / f"LOFAR_{class_id}_{fid}.csv"
            if not caminho.exists():
                caminho_alt = base_lofar_dir / class_id / f"LOFAR_{class_id}_{fid}.CSV"
                if caminho_alt.exists():
                    caminho = caminho_alt
                else:
                    raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
            df_temp = pd.read_csv(caminho)
            if "class_id" not in df_temp.columns:
                df_temp["class_id"] = class_id
            if "file_id" not in df_temp.columns:
                df_temp["file_id"] = fid
            dfs.append(df_temp)

    if not dfs:
        raise ValueError("Nenhum arquivo LOFAR foi carregado.")

    return pd.concat(dfs, ignore_index=True)


def extrair_x_y(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    x = df[feature_cols].to_numpy(dtype=np.float32)
    y_series = df["class_id"].astype(str).map(label_map)
    if y_series.isna().any():
        desconhecidas = df.loc[y_series.isna(), "class_id"].unique()
        raise ValueError(f"Classes não mapeadas encontradas: {desconhecidas}")
    y = y_series.to_numpy(dtype=np.int64)
    return x, y


def to_one_hot(targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(targets, num_classes=num_classes).float()


# ==============================================================================
# 3. EXPORTAÇÃO DOS PESOS POR CAMADA (.pth E .npy) DO MELHOR MODELO
# ==============================================================================
def salvar_pesos_camadas_state_dict(
    state_dict: dict[str, torch.Tensor],
    pasta_destino: Path,
    transpor_npy: bool = True,
) -> dict[str, tuple[int, ...]]:
    """
    Exporta os pesos das camadas 1 (fc1) e 2 (fc2) em ambos os formatos (.pth e .npy float32).
    """
    pasta_destino.mkdir(parents=True, exist_ok=True)

    torch.save(state_dict, pasta_destino / "CompactRegMLP_Sigmoid_512_32_4.pth")

    w1_pt = state_dict["fc1.weight"].detach().cpu().clone()  # (32, 512)
    b1_pt = state_dict["fc1.bias"].detach().cpu().clone()    # (32,)
    w2_pt = state_dict["fc2.weight"].detach().cpu().clone()  # (4, 32)
    b2_pt = state_dict["fc2.bias"].detach().cpu().clone()    # (4,)

    torch.save({"weight": w1_pt, "bias": b1_pt}, pasta_destino / "pesos_1.pth")
    torch.save({"weight": w2_pt, "bias": b2_pt}, pasta_destino / "pesos_2.pth")

    w1_np = w1_pt.numpy().T if transpor_npy else w1_pt.numpy()
    w2_np = w2_pt.numpy().T if transpor_npy else w2_pt.numpy()

    w1_np = np.ascontiguousarray(w1_np, dtype="<f4")
    b1_np = np.ascontiguousarray(b1_pt.numpy(), dtype="<f4")
    w2_np = np.ascontiguousarray(w2_np, dtype="<f4")
    b2_np = np.ascontiguousarray(b2_pt.numpy(), dtype="<f4")

    np.save(pasta_destino / "pesos_1.npy", w1_np)
    np.save(pasta_destino / "bias_1.npy", b1_np)
    np.save(pasta_destino / "pesos_2.npy", w2_np)
    np.save(pasta_destino / "bias_2.npy", b2_np)

    return {
        "pesos_1_pth": tuple(w1_pt.shape),
        "pesos_2_pth": tuple(w2_pt.shape),
        "pesos_1_npy": w1_np.shape,
        "pesos_2_npy": w2_np.shape,
    }


# ==============================================================================
# 4. AVALIAÇÃO, MÉTRICAS FOM (ACC, SP, F1) E PLOTAGEM PADRÃO IEEE
# ==============================================================================
def avaliar_loader_bce(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    num_classes: int,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    total = 0
    preds_all, targets_all, probs_all = [], [], []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            targets_oh = to_one_hot(targets, num_classes)

            outputs = model(inputs)  # Saída Sigmoid em [0, 1]
            loss = criterion(outputs, targets_oh)

            running_loss += loss.item() * inputs.size(0)
            total += targets.size(0)

            preds = torch.argmax(outputs, dim=1)
            probs_all.append(outputs.cpu().numpy().astype(np.float32))
            preds_all.append(preds.cpu().numpy())
            targets_all.append(targets.cpu().numpy())

    y_prob = np.concatenate(probs_all, axis=0)
    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    avg_loss = running_loss / total
    acc_pct = float((y_pred == y_true).mean() * 100.0)
    return avg_loss, acc_pct, y_true, y_pred, y_prob


def calcular_fom(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> tuple[float, float, float]:
    """
    Retorna (acc_pct, sp_pct, f1_macro_pct) no intervalo [0, 100].
    SP = sqrt(mean(recall_i) * (prod(recall_i) ** (1 / n_classes))).
    """
    acc = accuracy_score(y_true, y_pred) * 100.0
    f1_mac = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0

    recalls = recall_score(
        y_true,
        y_pred,
        labels=list(range(n_classes)),
        average=None,
        zero_division=0,
    ).astype(np.float64)

    arit_mean = float(np.mean(recalls))
    geom_mean = float(np.prod(recalls) ** (1.0 / n_classes))
    sp = float(np.sqrt(max(0.0, arit_mean * geom_mean))) * 100.0
    return acc, sp, f1_mac


def export_curva_ieee(
    trn: list[float],
    val: list[float],
    filename: Path,
    metric_kind: str,
    best_epoch: int | None = None,
    title: str = "",
) -> None:
    """
    Gera gráfico de curva de aprendizado calibrado para 1 coluna IEEE (3.5 in).
    metric_kind: 'loss' ou 'acc'
    """
    epochs = np.arange(1, len(trn) + 1)
    fig, ax = plt.subplots(figsize=(IEEE_COL_WIDTH, 2.35))

    ax.plot(epochs, trn, label="Treino", color="#1f77b4", linewidth=1.45)
    ax.plot(epochs, val, label="Validação", color="#d95f02", linewidth=1.45, linestyle="--")

    if best_epoch is not None and 1 <= best_epoch <= len(trn):
        ax.axvline(
            x=best_epoch,
            color="#4d4d4d",
            linestyle=":",
            linewidth=1.0,
            label=f"Melhor época ({best_epoch})",
        )

    ax.set_xlabel("Época")
    if metric_kind == "acc":
        ax.set_ylabel("Acurácia (%)")
        leg_loc = "lower right"
    else:
        ax.set_ylabel("Perda (BCE)")
        leg_loc = "upper right"

    if INCLUIR_TITULO_FIGURAS and title:
        ax.set_title(title, pad=6)

    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.5)
    ax.set_xlim(1, max(2, len(trn)))
    ax.legend(loc=leg_loc, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.4)
    salvar_figura_ieee(fig, filename)


def plot_cm_single_ieee(
    cm_pct: np.ndarray,
    labels: list[str],
    filename: Path,
    title: str = "",
) -> None:
    """
    Matriz de confusão individual (em %) dimensionada para meia coluna IEEE (3.5 in),
    com números grandes e nítidos.
    """
    fig, ax = plt.subplots(figsize=(IEEE_COL_WIDTH, 3.15))
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Taxa por Classe Real (%)", fontsize=8.5, labelpad=6)
    cbar.ax.tick_params(labelsize=8.0)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Classe Predita", fontsize=9.5, labelpad=5)
    ax.set_ylabel("Classe Real", fontsize=9.5, labelpad=5)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_pct[i, j]
            cor_txt = "white" if val >= 50.0 else "black"
            ax.text(
                j,
                i,
                f"{fmt_num(val, 2)}%",
                ha="center",
                va="center",
                color=cor_txt,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    if INCLUIR_TITULO_FIGURAS and title:
        ax.set_title(title, fontsize=8.5, pad=6)

    fig.tight_layout(pad=0.35)
    salvar_figura_ieee(fig, filename)


def plot_cm_mean_std_ieee(
    cm_mean: np.ndarray,
    cm_std: np.ndarray,
    labels: list[str],
    filename: Path,
    title: str = "",
) -> None:
    """
    Matriz de confusão consolidada 10-Fold (Média ± DP em %) para meia coluna IEEE (3.5 in).
    Hierarquia tipográfica: Média em 9.0 pt negrito acima do ± DP em 7.5 pt.
    """
    fig, ax = plt.subplots(figsize=(IEEE_COL_WIDTH, 3.15))
    im = ax.imshow(cm_mean, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Taxa Média por Classe Real (%)", fontsize=8.5, labelpad=6)
    cbar.ax.tick_params(labelsize=8.0)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Classe Predita", fontsize=9.5, labelpad=5)
    ax.set_ylabel("Classe Real", fontsize=9.5, labelpad=5)

    for i in range(len(labels)):
        for j in range(len(labels)):
            m_val = cm_mean[i, j]
            s_val = cm_std[i, j]
            cor_txt = "white" if m_val >= 50.0 else "black"

            ax.text(
                j,
                i - 0.11,
                f"{fmt_num(m_val, 2)}%",
                ha="center",
                va="center",
                color=cor_txt,
                fontsize=9.0,
                fontweight="bold",
            )
            ax.text(
                j,
                i + 0.17,
                f"± {fmt_num(s_val, 2)}%",
                ha="center",
                va="center",
                color=cor_txt,
                fontsize=7.5,
                fontweight="normal",
            )

    if INCLUIR_TITULO_FIGURAS and title:
        ax.set_title(title, fontsize=8.0, pad=6)

    fig.tight_layout(pad=0.35)
    salvar_figura_ieee(fig, filename)


def formatar_tabela_cm_texto(
    cm_mean: np.ndarray,
    cm_std: np.ndarray,
    labels: list[str],
) -> str:
    linhas = ["Matriz de Confusão Consolidada (Média ± DP % por Classe Real):"]
    cabecalho = "Real \\ Pred | " + " | ".join(f"{c:^17}" for c in labels)
    linhas.append(cabecalho)
    linhas.append("-" * len(cabecalho))
    for i, c in enumerate(labels):
        celulas = [
            f"{cm_mean[i, j]:6.2f} ± {cm_std[i, j]:5.2f}%"
            for j in range(len(labels))
        ]
        linhas.append(f"{c:^11} | " + " | ".join(f"{cel:^17}" for cel in celulas))
    return "\n".join(linhas)


# ==============================================================================
# 5. PIPELINE PRINCIPAL (10-FOLD ESTRATIFICADO GLOBAL 70/20/10)
# ==============================================================================
if __name__ == "__main__":
    configurar_estilo_ieee()

    # --- CAMPO DE CONFIGURAÇÃO ---
    NUM_EPOCHS = 200           # Padrão fixado: 200 épocas
    PATIENCE = 10              # Padrão fixado: patience 10
    MIN_DELTA = 0.0
    LEARNING_RATE = 5e-4
    BATCH_SIZE = 32
    EVAL_BATCH_SIZE = 512
    HIDDEN_SIZE = 32
    DROPOUT_RATE = 0.1
    WEIGHT_DECAY = 1e-4
    N_FOLDS = 10               # 10-fold estratificado global (70% treino / 20% val / 10% teste)
    PRINT_EVERY = 5
    USAR_STANDARD_SCALER = True
    TRANSPOR_PESOS_NPY = True  # True -> pesos_1.npy (512, 32) e pesos_2.npy (32, 4)
    SEED = 42

    DIR_BASE_MODELOS = Path(
        r"C:\Users\Bem-Vindo\Desktop\Acustica\Doutorado\Disciplinas"
        r"\Aprendizado_Profundo_Natanael\Trabalho_ML\Modelos"
    )
    NOME_EXPERIMENTO = (
        "resultados_mlp_512_32_4_sigmoid_bn_drop01_wd1e4_200ep_pat10_split70_20_10_10kfold"
    )
    PASTA_SAIDA = DIR_BASE_MODELOS / NOME_EXPERIMENTO
    # -----------------------------

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Executando MLP 512 > {HIDDEN_SIZE} > 4 Sigmoid/BCE "
        f"(10-Fold | até {NUM_EPOCHS} épocas | pat={PATIENCE}) em: {device}"
    )

    pasta_curvas = PASTA_SAIDA / "curvas_folds"
    pasta_cm_folds = PASTA_SAIDA / "matrizes_confusao_folds"
    pasta_modelos = PASTA_SAIDA / "modelos_folds"
    pasta_pesos_melhor = PASTA_SAIDA / "pesos_camadas_melhor_fold"
    for p in (PASTA_SAIDA, pasta_curvas, pasta_cm_folds, pasta_modelos):
        p.mkdir(parents=True, exist_ok=True)

    base_lofar_dir = Path(
        r"C:\Users\Bem-Vindo\Desktop\Acustica\Doutorado\Disciplinas"
        r"\Aprendizado_Profundo_Natanael\Trabalho_ML\Database\LOFAR"
    )

    classes_ordenadas = ["A", "B", "C", "D"]
    num_classes = len(classes_ordenadas)
    label_map = {c: idx for idx, c in enumerate(classes_ordenadas)}
    feature_cols = [f"feature_{i}" for i in range(512)]
    ids_gravacoes = list(range(1, 11))  # 1 a 10

    # 1) Lê todos os arquivos LOFAR A..D (1..10)
    print("Carregando janelas LOFAR (A..D, gravações 1..10)...")
    df_all = carregar_todos_lofar(base_lofar_dir, classes_ordenadas, ids_gravacoes)
    faltantes = [col for col in feature_cols if col not in df_all.columns]
    if faltantes:
        raise KeyError(f"Colunas esperadas não encontradas nos CSVs: {faltantes[:5]}")

    x_all, y_all = extrair_x_y(df_all, feature_cols, label_map)
    del df_all
    gc.collect()
    print(f"Total de amostras LOFAR carregadas: {len(y_all)} | Dimensão de entrada: {x_all.shape[1]}")

    # 2) Gera 10 partições estratificadas disjuntas (10% cada)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    particoes = [idx_part for _, idx_part in skf.split(x_all, y_all)]

    model_config = {
        "architecture": "CompactRegSigmoidMLP",
        "input_size": int(x_all.shape[1]),
        "hidden_size": HIDDEN_SIZE,
        "output_size": num_classes,
        "dropout_rate": DROPOUT_RATE,
        "activations": ["Sigmoid", "Sigmoid"],
        "loss": "BCELoss",
        "classes": classes_ordenadas,
    }

    # Estruturas para consolidar os 10 folds
    registros_folds = []
    cm_folds_pct = []
    all_y_true, all_y_pred, all_y_prob, all_fold_ids = [], [], [], []
    historicos_npz: dict[str, np.ndarray] = {}

    melhor_val_loss_global = float("inf")
    melhor_checkpoint_global = None
    total_params = None

    tempo_total_inicio = time.time()

    for k in range(N_FOLDS):
        fold_num = k + 1
        tempo_fold_inicio = time.time()

        # Rotação circular 70% treino / 20% validação / 10% teste
        idx_test = particoes[k]
        idx_val = np.concatenate([particoes[(k + 1) % N_FOLDS], particoes[(k + 2) % N_FOLDS]])
        idx_train = np.concatenate([particoes[(k + j) % N_FOLDS] for j in range(3, N_FOLDS)])

        x_train, y_train = x_all[idx_train], y_all[idx_train]
        x_val, y_val = x_all[idx_val], y_all[idx_val]
        x_test, y_test = x_all[idx_test], y_all[idx_test]

        if USAR_STANDARD_SCALER:
            scaler = sk_proc.StandardScaler()
            x_train = scaler.fit_transform(x_train).astype(np.float32)
            x_val = scaler.transform(x_val).astype(np.float32)
            x_test = scaler.transform(x_test).astype(np.float32)
            scaler_mean = scaler.mean_.astype(np.float32)
            scaler_scale = scaler.scale_.astype(np.float32)
        else:
            scaler_mean, scaler_scale = None, None

        print(
            f"\n==================== FOLD {fold_num:02d}/{N_FOLDS} ====================\n"
            f"Treino: {len(y_train)} ({len(y_train)/len(y_all)*100:.1f}%) | "
            f"Validação: {len(y_val)} ({len(y_val)/len(y_all)*100:.1f}%) | "
            f"Teste: {len(y_test)} ({len(y_test)/len(y_all)*100:.1f}%)"
        )

        # Reinicialização determinística por fold
        seed_fold = SEED + fold_num
        random.seed(seed_fold)
        np.random.seed(seed_fold)
        torch.manual_seed(seed_fold)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_fold)

        generator_treino = torch.Generator()
        generator_treino.manual_seed(seed_fold)

        # Evita erro de BatchNorm1d caso o último mini-batch de treino tenha tamanho 1
        drop_last_treino = (len(y_train) % BATCH_SIZE) == 1

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=drop_last_treino,
            generator=generator_treino,
        )
        val_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
        )
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test)),
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
        )

        model = CompactRegSigmoidMLP(
            input_size=x_train.shape[1],
            hidden_size=HIDDEN_SIZE,
            output_size=num_classes,
            dropout_rate=DROPOUT_RATE,
        ).to(device)

        if total_params is None:
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Parâmetros treináveis da MLP Sigmoid: {total_params:,}")

        criterion = nn.BCELoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        tr_err, val_err, tr_acc, val_acc = [], [], [], []
        best_val_loss = float("inf")
        best_model_weights = copy.deepcopy(model.state_dict())
        best_epoch = 0
        epochs_sem_melhora = 0

        for epoch in range(NUM_EPOCHS):
            model.train()
            running_loss = 0.0
            correct_train = 0
            total_train = 0

            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                targets_oh = to_one_hot(targets, num_classes)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets_oh)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_train += targets.size(0)
                correct_train += (predicted == targets).sum().item()

            epoch_loss = running_loss / total_train
            epoch_acc = (correct_train / total_train) * 100.0
            tr_err.append(epoch_loss)
            tr_acc.append(epoch_acc)

            loss_val, acc_val, _, _, _ = avaliar_loader_bce(
                model, val_loader, criterion, num_classes, device
            )
            val_err.append(loss_val)
            val_acc.append(acc_val)

            if loss_val < (best_val_loss - MIN_DELTA):
                best_val_loss = loss_val
                best_model_weights = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
                epochs_sem_melhora = 0
            else:
                epochs_sem_melhora += 1

            if (epoch + 1) % PRINT_EVERY == 0 or epoch == 0 or epochs_sem_melhora >= PATIENCE:
                print(
                    f"[Fold {fold_num:02d}] Epoch [{epoch+1:3d}/{NUM_EPOCHS}] | "
                    f"Train Acc: {epoch_acc:.2f}% | Val Acc: {acc_val:.2f}% | "
                    f"Train Loss: {epoch_loss:.4f} | Val Loss: {loss_val:.4f} | "
                    f"Sem melhora: {epochs_sem_melhora}/{PATIENCE}"
                )

            if epochs_sem_melhora >= PATIENCE:
                print(
                    f"⏹️ [Fold {fold_num:02d}] Early stopping na época {epoch+1}. "
                    f"Melhor Val Loss: {best_val_loss:.4f} (época {best_epoch})."
                )
                break

        tempo_fold = time.time() - tempo_fold_inicio
        epocas_exec = len(tr_err)

        # Restaura os pesos da melhor época na validação
        model.load_state_dict(best_model_weights)

        _, acc_val_final, _, _, _ = avaliar_loader_bce(
            model, val_loader, criterion, num_classes, device
        )
        _, _, y_test_eval, pred_test, prob_test = avaliar_loader_bce(
            model, test_loader, criterion, num_classes, device
        )
        acc_test, sp_test, f1_test = calcular_fom(y_test_eval, pred_test, num_classes)
        train_acc_best = tr_acc[best_epoch - 1] if best_epoch > 0 else tr_acc[-1]

        print(
            f"--> Resultado Fold {fold_num:02d} (Melhor Ep {best_epoch}/{epocas_exec} | "
            f"Tempo {formatar_tempo_hms(tempo_fold)}): "
            f"ACC = {acc_test:.2f}% | SP = {sp_test:.2f}% | F1 = {f1_test:.2f}%"
        )

        # Matriz de confusão do fold (normalizada por classe real em %)
        cm_fold = (
            confusion_matrix(
                y_test_eval,
                pred_test,
                labels=list(range(num_classes)),
                normalize="true",
            )
            * 100.0
        )
        cm_folds_pct.append(cm_fold)

        all_y_true.append(y_test_eval)
        all_y_pred.append(pred_test)
        all_y_prob.append(prob_test)
        all_fold_ids.append(np.full(len(y_test_eval), fold_num, dtype=np.int32))

        historicos_npz[f"fold_{fold_num:02d}_tr_loss"] = np.asarray(tr_err, dtype=np.float32)
        historicos_npz[f"fold_{fold_num:02d}_val_loss"] = np.asarray(val_err, dtype=np.float32)
        historicos_npz[f"fold_{fold_num:02d}_tr_acc"] = np.asarray(tr_acc, dtype=np.float32)
        historicos_npz[f"fold_{fold_num:02d}_val_acc"] = np.asarray(val_acc, dtype=np.float32)

        registros_folds.append(
            {
                "fold": fold_num,
                "epocas_executadas": epocas_exec,
                "melhor_epoca": best_epoch,
                "best_val_loss": best_val_loss,
                "train_acc_best_pct": train_acc_best,
                "val_acc_best_pct": acc_val_final,
                "test_acc_pct": acc_test,
                "test_sp_pct": sp_test,
                "test_f1_pct": f1_test,
                "tempo_s": tempo_fold,
            }
        )

        # Figuras individuais do fold em padrão IEEE (PNG 600 DPI + PDF vetorial)
        export_curva_ieee(
            tr_err,
            val_err,
            pasta_curvas / f"loss_fold_{fold_num:02d}.png",
            metric_kind="loss",
            best_epoch=best_epoch,
            title=f"Perda (BCE) — MLP Sigmoid LOFAR (Fold {fold_num:02d})",
        )
        export_curva_ieee(
            tr_acc,
            val_acc,
            pasta_curvas / f"acc_fold_{fold_num:02d}.png",
            metric_kind="acc",
            best_epoch=best_epoch,
            title=f"Acurácia — MLP Sigmoid LOFAR (Fold {fold_num:02d})",
        )
        plot_cm_single_ieee(
            cm_fold,
            classes_ordenadas,
            pasta_cm_folds / f"matriz_confusao_teste_fold_{fold_num:02d}.png",
            title=f"Fold {fold_num:02d} (ACC: {fmt_num(acc_test, 2)}%)",
        )

        # Checkpoint autocontido para emprego posterior (compatível com weights_only=True)
        weights_cpu = {k_w: v_w.detach().cpu() for k_w, v_w in best_model_weights.items()}
        checkpoint_fold = {
            "model_state_dict": weights_cpu,
            "model_config": model_config,
            "preprocessing": {
                "usar_standard_scaler": USAR_STANDARD_SCALER,
                "mean": torch.from_numpy(scaler_mean) if scaler_mean is not None else None,
                "scale": torch.from_numpy(scaler_scale) if scaler_scale is not None else None,
            },
            "training_info": {
                "fold": fold_num,
                "seed": seed_fold,
                "best_epoch": best_epoch,
                "epochs_executed": epocas_exec,
                "best_val_loss": float(best_val_loss),
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "batch_size": BATCH_SIZE,
                "patience": PATIENCE,
            },
            "metrics": {
                "train_acc_best_pct": float(train_acc_best),
                "val_acc_best_pct": float(acc_val_final),
                "test_acc_pct": float(acc_test),
                "test_sp_pct": float(sp_test),
                "test_f1_pct": float(f1_test),
            },
        }
        torch.save(
            checkpoint_fold,
            pasta_modelos / f"checkpoint_CompactRegSigmoidMLP_512_32_4_fold_{fold_num:02d}.pth",
        )

        if best_val_loss < melhor_val_loss_global:
            melhor_val_loss_global = best_val_loss
            melhor_checkpoint_global = checkpoint_fold

        # Libera memória entre folds
        del train_loader, val_loader, test_loader, x_train, x_val, x_test, model, optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tempo_total = time.time() - tempo_total_inicio
    tempo_hms = formatar_tempo_hms(tempo_total)

    # Salva melhor checkpoint global para deploy + pesos por camada (.pth e .npy)
    shapes_salvos = None
    if melhor_checkpoint_global is not None:
        torch.save(melhor_checkpoint_global, PASTA_SAIDA / "melhor_modelo_deploy.pth")
        shapes_salvos = salvar_pesos_camadas_state_dict(
            state_dict=melhor_checkpoint_global["model_state_dict"],
            pasta_destino=pasta_pesos_melhor,
            transpor_npy=TRANSPOR_PESOS_NPY,
        )

    # 3) Consolidação estatística dos 10 folds (Média ± DP com ddof=1)
    df_metricas = pd.DataFrame(registros_folds)
    df_metricas.to_csv(PASTA_SAIDA / "metricas_por_fold.csv", index=False)

    accs_arr = df_metricas["test_acc_pct"].to_numpy(dtype=np.float64)
    sps_arr = df_metricas["test_sp_pct"].to_numpy(dtype=np.float64)
    f1s_arr = df_metricas["test_f1_pct"].to_numpy(dtype=np.float64)
    val_accs_arr = df_metricas["val_acc_best_pct"].to_numpy(dtype=np.float64)
    tr_accs_arr = df_metricas["train_acc_best_pct"].to_numpy(dtype=np.float64)
    best_eps_arr = df_metricas["melhor_epoca"].to_numpy(dtype=np.float64)
    exec_eps_arr = df_metricas["epocas_executadas"].to_numpy(dtype=np.float64)

    acc_mean, acc_std = float(np.mean(accs_arr)), float(np.std(accs_arr, ddof=1))
    sp_mean, sp_std = float(np.mean(sps_arr)), float(np.std(sps_arr, ddof=1))
    f1_mean, f1_std = float(np.mean(f1s_arr)), float(np.std(f1s_arr, ddof=1))
    val_mean, val_std = float(np.mean(val_accs_arr)), float(np.std(val_accs_arr, ddof=1))
    tr_mean, tr_std = float(np.mean(tr_accs_arr)), float(np.std(tr_accs_arr, ddof=1))

    cm_folds_arr = np.stack(cm_folds_pct, axis=0)  # (10, 4, 4)
    cm_mean = np.mean(cm_folds_arr, axis=0)
    cm_std = np.std(cm_folds_arr, axis=0, ddof=1)

    # Figura principal: Matriz de Confusão Consolidada 10-Fold (IEEE meia coluna)
    plot_cm_mean_std_ieee(
        cm_mean,
        cm_std,
        classes_ordenadas,
        PASTA_SAIDA / "matriz_confusao_teste_media_std.png",
        title=(
            f"MLP Sigmoid LOFAR (10-Fold) | ACC: {fmt_num(acc_mean, 2)}±{fmt_num(acc_std, 2)}% | "
            f"SP: {fmt_num(sp_mean, 2)}±{fmt_num(sp_std, 2)}%"
        ),
    )

    # Salva pacote completo de avaliação (.npz) para re-plotagem/análise futura sem retreinar
    np.savez_compressed(
        PASTA_SAIDA / "dados_avaliacao_10kfold.npz",
        classes=np.asarray(classes_ordenadas),
        y_true=np.concatenate(all_y_true, axis=0),
        y_pred=np.concatenate(all_y_pred, axis=0),
        y_prob=np.concatenate(all_y_prob, axis=0),
        fold_ids=np.concatenate(all_fold_ids, axis=0),
        cm_folds_pct=cm_folds_arr.astype(np.float32),
        cm_mean_pct=cm_mean.astype(np.float32),
        cm_std_pct=cm_std.astype(np.float32),
        acc_folds=accs_arr.astype(np.float32),
        sp_folds=sps_arr.astype(np.float32),
        f1_folds=f1s_arr.astype(np.float32),
        **historicos_npz,
    )

    melhor_fold_idx = int(melhor_checkpoint_global["training_info"]["fold"])
    tabela_cm_txt = formatar_tabela_cm_texto(cm_mean, cm_std, classes_ordenadas)

    linha_pesos = ""
    if shapes_salvos is not None:
        linha_pesos = (
            f"Pesos do melhor fold (.pth): pesos_1.pth {shapes_salvos['pesos_1_pth']} | "
            f"pesos_2.pth {shapes_salvos['pesos_2_pth']}\n"
            f"Pesos do melhor fold (.npy, float32): pesos_1.npy {shapes_salvos['pesos_1_npy']} | "
            f"pesos_2.npy {shapes_salvos['pesos_2_npy']}\n"
        )

    resumo = (
        f"Tempo total (10 folds): {tempo_total:.2f}s ({tempo_hms})\n"
        f"Modelo: CompactRegSigmoidMLP (512 > {HIDDEN_SIZE} > {num_classes}) | Parâmetros: {total_params:,}\n"
        f"Ativações: Sigmoid (oculta) + Sigmoid (saída) | Perda: BCELoss (one-hot)\n"
        f"Entrada: Vetor LOFAR 1D (512 bins) | Total de amostras: {len(y_all)}\n"
        f"Protocolo: 10-Fold Estratificado Global (70% treino / 20% validação / 10% teste por fold, seed={SEED})\n"
        f"Épocas máx./fold: {NUM_EPOCHS} | Patience: {PATIENCE} | "
        f"Melhor época média: {np.mean(best_eps_arr):.1f} ± {np.std(best_eps_arr, ddof=1):.1f} | "
        f"Épocas exec. média: {np.mean(exec_eps_arr):.1f} ± {np.std(exec_eps_arr, ddof=1):.1f}\n"
        f"Hiperparâmetros: Adam(lr={LEARNING_RATE}, wd={WEIGHT_DECAY}), batch={BATCH_SIZE}\n"
        f"Regularizações: StandardScaler={USAR_STANDARD_SCALER}, BatchNorm1d({HIDDEN_SIZE}), Dropout={DROPOUT_RATE}, WeightDecay={WEIGHT_DECAY}, EarlyStopping(pat={PATIENCE})\n"
        f"Melhor checkpoint salvo para deploy: Fold {melhor_fold_idx:02d} (Val Loss: {melhor_val_loss_global:.6f})\n"
        f"{linha_pesos}"
        f"------------------------------------------------------------------------\n"
        f"Treino ACC (melhor época) (%):    {tr_mean:.2f} ± {tr_std:.2f}\n"
        f"Validação ACC (melhor época) (%): {val_mean:.2f} ± {val_std:.2f}\n"
        f"Teste ACC (%):                    {acc_mean:.2f} ± {acc_std:.2f}\n"
        f"Teste SP  (%):                    {sp_mean:.2f} ± {sp_std:.2f}\n"
        f"Teste F1  (%):                    {f1_mean:.2f} ± {f1_std:.2f}\n"
        f"------------------------------------------------------------------------\n"
        f"{tabela_cm_txt}\n"
    )

    with open(PASTA_SAIDA / "resumo_fom_10kfold.txt", "w", encoding="utf-8") as f:
        f.write(resumo)

    print("\n" + "=" * 72)
    print(resumo.strip())
    print("=" * 72)
    print(f"✅ Processo concluído. Resultados salvos em:\n   {PASTA_SAIDA}")