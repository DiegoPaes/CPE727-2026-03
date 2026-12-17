# -*- coding: utf-8 -*-
"""
CNN 2D Compacta REGULARIZADA (16 -> 32 -> 64 + GAP -> 4) para MFCCgramas (32 x T=8)
com 10-Fold Estratificado Global (70% treino / 20% validação / 10% teste por fold):
- Lê todos os arquivos MFCC_<classe>_<1..10>.csv para classes A, B, C, D
- Monta patches 2D (1, 32, T=8) respeitando as fronteiras de cada gravação (class_id, file_id)
- Divide os patches globais em 10 partições estratificadas disjuntas (10% cada) e rotaciona:
  fold k -> 1 partição (10%) teste | 2 partições (20%) validação | 7 partições (70%) treino
- Cada patch entra no conjunto de teste exatamente uma vez ao longo dos 10 folds
- Padronização por coeficiente MFCC ajustada exclusivamente no treino de cada fold
- Regularizações ativas e calibradas para entrada compacta (32 x 8):
  * BatchNorm2d em todos os blocos convolucionais (Conv2d com bias=False)
  * Dropout2d progressivo (0.10 no bloco 2 e 0.15 no bloco 3)
  * Global Average Pooling (AdaptiveAvgPool2d)
  * Dropout (0.25) na camada classificadora
  * Weight Decay (1e-3) no otimizador Adam
  * Early Stopping (patience = 10) até 200 épocas por fold com restauração dos melhores pesos
- Gera:
  * 10 matrizes de confusão individualizadas (1 por fold)
  * 1 matriz de confusão consolidada de teste com Média ± Desvio Padrão (%) em cada célula
  * Curvas de loss e acc por fold
  * FOM (ACC, SP, F1-score) por fold (CSV) e resumo geral com Média ± Desvio Padrão (TXT)
"""

import copy
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# 1. DEFINIÇÃO DA CNN 2D COMPACTA REGULARIZADA PARA MFCC (1, 32, 8)
# ==============================================================================
class CompactMFCCCNN(nn.Module):
    """
    Entrada esperada: (Batch, 1, 32, 8)
      Bloco 1: Conv2d(1 -> 16, k=3, p=1) + BN + ReLU + MaxPool(2, 2) -> (B, 16, 16, 4)
      Bloco 2: Conv2d(16 -> 32, k=3, p=1) + BN + ReLU + MaxPool(2, 2) + Dropout2d(0.10) -> (B, 32, 8, 2)
      Bloco 3: Conv2d(32 -> 64, k=3, p=1) + BN + ReLU + MaxPool(2, 2) + Dropout2d(0.15) -> (B, 64, 4, 1)
      GAP:     AdaptiveAvgPool2d((1, 1)) -> (B, 64, 1, 1) -> Flatten -> (B, 64)
      Saída:   Dropout(0.25) + Linear(64 -> num_classes) (logits brutos para CrossEntropyLoss)
    """

    def __init__(
        self,
        num_classes: int = 4,
        drop2d_block2: float = 0.10,
        drop2d_block3: float = 0.15,
        drop_fc: float = 0.25,
    ):
        super().__init__()
        self.features = nn.Sequential(
            # Bloco 1: (1, 32, 8) -> (16, 16, 4)
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),

            # Bloco 2: (16, 16, 4) -> (32, 8, 2)
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout2d(p=drop2d_block2),

            # Bloco 3: (32, 8, 2) -> (64, 4, 1)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout2d(p=drop2d_block3),

            # Global Average Pooling -> (64, 1, 1)
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=drop_fc),
            nn.Linear(64, num_classes),  # Logits brutos (CrossEntropyLoss aplica LogSoftmax)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


# ==============================================================================
# 2. LEITURA DOS CSVs, PATCHES MFCC (T = 8), SPLITS 10-FOLD E PADRONIZAÇÃO
# ==============================================================================
def localizar_csv_mfcc(base_mfcc_dir: Path, class_id: str, file_id: int) -> Path:
    for ext in ("csv", "CSV"):
        caminho = base_mfcc_dir / class_id / f"MFCC_{class_id}_{file_id}.{ext}"
        if caminho.exists():
            return caminho
    raise FileNotFoundError(
        f"Arquivo não encontrado: {base_mfcc_dir / class_id / f'MFCC_{class_id}_{file_id}.csv'}"
    )


def carregar_e_montar_patches_mfcc(
    base_mfcc_dir: Path,
    classes: list[str],
    file_ids: list[int],
    feature_cols: list[str],
    label_map: dict[str, int],
    t_steps: int = 8,
    stride: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lê cada arquivo MFCC_<classe>_<id>.csv individualmente e empilha blocos de
    `t_steps` janelas consecutivas em patches 2D de formato (1, 32, t_steps),
    garantindo que nenhum patch misture gravações distintas.
    """
    patches = []
    labels = []

    for class_id in classes:
        y_idx = label_map[class_id]
        for fid in file_ids:
            caminho = localizar_csv_mfcc(base_mfcc_dir, class_id, fid)
            df_temp = pd.read_csv(caminho)

            faltantes = [c for c in feature_cols if c not in df_temp.columns]
            if faltantes:
                raise KeyError(
                    f"Colunas ausentes em {caminho.name}: {faltantes[:5]}"
                )

            matriz = df_temp[feature_cols].to_numpy(dtype=np.float32)  # (n_janelas, 32)
            n_janelas = matriz.shape[0]

            if n_janelas < t_steps:
                print(
                    f"⚠️ Aviso: {caminho.name} possui apenas {n_janelas} janelas "
                    f"(< T={t_steps}) e foi ignorado."
                )
                continue

            for inicio in range(0, n_janelas - t_steps + 1, stride):
                bloco = matriz[inicio : inicio + t_steps, :]  # (T, 32)
                # Transpõe para (32, T) e adiciona eixo de canal -> (1, 32, T)
                patches.append(bloco.T[np.newaxis, :, :])
                labels.append(y_idx)

    if not patches:
        raise ValueError("Nenhum patch MFCC foi gerado.")

    X = np.stack(patches, axis=0).astype(np.float32)  # (N, 1, 32, T)
    y = np.asarray(labels, dtype=np.int64)            # (N,)
    return X, y


def gerar_splits_estratificados_70_20_10(
    y_all: np.ndarray,
    n_folds: int = 10,
    seed: int = 42,
):
    """
    Divide o conjunto global de patches em `n_folds` partições estratificadas disjuntas
    (10% cada quando n_folds=10) e monta `n_folds` rodadas circulares:
      - Teste:      1 partição  (10%)
      - Validação:  2 partições (20%)
      - Treino:     7 partições (70%)
    """
    if n_folds < 4:
        raise ValueError(
            "Use pelo menos 4 folds para separar treino, validação (2 partições) e teste (1 partição)."
        )

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dummy_x = np.zeros(len(y_all), dtype=np.int8)
    particoes = [test_idx for _, test_idx in skf.split(dummy_x, y_all)]

    splits = []
    for k in range(n_folds):
        idx_test = particoes[k]
        idx_val = np.concatenate([
            particoes[(k + 1) % n_folds],
            particoes[(k + 2) % n_folds],
        ])
        idx_train = np.concatenate([
            particoes[(k + offset) % n_folds]
            for offset in range(3, n_folds)
        ])

        splits.append(
            {
                "fold": k + 1,
                "train_idx": idx_train,
                "val_idx": idx_val,
                "test_idx": idx_test,
            }
        )
    return splits


def padronizar_por_coeficiente(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Padroniza cada um dos 32 coeficientes MFCC (média 0, desvio 1) usando
    exclusivamente as estatísticas do conjunto de treino (eixos N e T).
    Shape esperado: (N, 1, 32, T).
    """
    mean = x_train.mean(axis=(0, 3), keepdims=True)  # (1, 1, 32, 1)
    std = x_train.std(axis=(0, 3), keepdims=True)    # (1, 1, 32, 1)
    std = np.where(std < eps, 1.0, std)

    x_train_norm = ((x_train - mean) / std).astype(np.float32)
    x_val_norm = ((x_val - mean) / std).astype(np.float32)
    x_test_norm = ((x_test - mean) / std).astype(np.float32)
    return x_train_norm, x_val_norm, x_test_norm


# ==============================================================================
# 3. AVALIAÇÃO, MÉTRICAS FOM (ACC, SP, F1) E PLOTAGEM
# ==============================================================================
def avaliar_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    total = 0
    preds_all, targets_all = [], []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            total += targets.size(0)

            preds = torch.argmax(outputs, dim=1)
            preds_all.append(preds.cpu().numpy())
            targets_all.append(targets.cpu().numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    avg_loss = running_loss / total
    acc_pct = float((y_pred == y_true).mean() * 100.0)
    return avg_loss, acc_pct, y_true, y_pred


def calcular_fom(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int):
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


def export_trn(trn, val, filename, metric_name, title_extra="", log_scale=False):
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(trn) + 1), trn, label=f"Training {metric_name}")
    plt.plot(range(1, len(val) + 1), val, label=f"Validation {metric_name}")
    plt.xlabel("Epoch")
    plt.ylabel(metric_name)
    plt.title(f"Training and Validation {metric_name}{title_extra}")
    plt.legend()
    if log_scale:
        plt.semilogx()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def plot_cm_individual(cm_norm: np.ndarray, labels: list[str], title: str, filename: Path):
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=labels)
    disp.plot(cmap="Blues", ax=ax, values_format=".2%")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def plot_cm_media_std(
    cms_norm: list[np.ndarray],
    labels: list[str],
    title: str,
    filename: Path,
):
    """
    Plota uma única matriz de confusão consolidada exibindo Média ± Desvio Padrão (%)
    calculados célula a célula a partir das matrizes normalizadas de cada fold.
    """
    cms_pct = np.stack(cms_norm, axis=0) * 100.0  # shape: (n_folds, n_classes, n_classes)
    cm_mean = np.mean(cms_pct, axis=0)
    cm_std = np.std(cms_pct, axis=0, ddof=1) if cms_pct.shape[0] > 1 else np.zeros_like(cm_mean)

    n_classes = len(labels)
    fig, ax = plt.subplots(figsize=(8.8, 8.0))
    im = ax.imshow(cm_mean, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Taxa Média por Classe Real (%)", rotation=270, labelpad=15)

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )

    thresh = 50.0
    for i in range(n_classes):
        for j in range(n_classes):
            cor_texto = "white" if cm_mean[i, j] > thresh else "black"
            texto = f"{cm_mean[i, j]:.2f}%\n± {cm_std[i, j]:.2f}%"
            ax.text(
                j,
                i,
                texto,
                ha="center",
                va="center",
                color=cor_texto,
                fontsize=11,
                fontweight="bold" if i == j else "normal",
            )

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

    return cm_mean, cm_std


# ==============================================================================
# 4. PIPELINE PRINCIPAL (10-FOLD ESTRATIFICADO GLOBAL 70/20/10)
# ==============================================================================
if __name__ == "__main__":
    # --- CAMPO DE CONFIGURAÇÃO ---
    T_STEPS = 8           # Número de janelas MFCC consecutivas por patch 2D
    STRIDE = 8            # 8 = sem sobreposição entre patches consecutivos
    NUM_EPOCHS = 200
    PATIENCE = 10
    MIN_DELTA = 0.0
    BATCH_SIZE = 32
    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-3   # Regularização L2 no Adam
    DROP2D_B2 = 0.10      # Dropout2d no bloco convolucional 2
    DROP2D_B3 = 0.15      # Dropout2d no bloco convolucional 3
    DROP_FC = 0.25        # Dropout antes da camada linear de saída
    N_FOLDS = 10          # 10 partições -> 70% treino / 20% validação / 10% teste por fold
    PRINT_EVERY = 5
    USAR_PADRONIZACAO = True
    SALVAR_PESOS_POR_FOLD = True
    SEED = 42
    PASTA_SAIDA = Path(
        "resultados_cnn_MFCC_T8_16_32_64_4_regularizada_200epocas_pat10_split70_20_10_10kfold"
    )
    # -----------------------------

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executando CNN MFCC REGULARIZADA ({N_FOLDS}-Fold 70/20/10) em: {device}")

    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    pasta_curvas = PASTA_SAIDA / "curvas_folds"
    pasta_cm_folds = PASTA_SAIDA / "matrizes_confusao_folds"
    pasta_curvas.mkdir(parents=True, exist_ok=True)
    pasta_cm_folds.mkdir(parents=True, exist_ok=True)
    if SALVAR_PESOS_POR_FOLD:
        pasta_modelos = PASTA_SAIDA / "modelos_folds"
        pasta_modelos.mkdir(parents=True, exist_ok=True)

    base_mfcc_dir = Path(
        r"C:\Users\Bem-Vindo\Desktop\Acustica\Doutorado\Disciplinas"
        r"\Aprendizado_Profundo_Natanael\Trabalho_ML\Database\MFCC"
    )

    classes_ordenadas = ["A", "B", "C", "D"]
    label_map = {c: idx for idx, c in enumerate(classes_ordenadas)}
    feature_cols = [f"feature_{i}" for i in range(32)]
    ids_gravacoes = list(range(1, 11))  # 1 a 10

    # 1) Carrega A..D (1..10) e monta todos os patches MFCC (1, 32, T=8)
    print(f"Montando patches 2D MFCC (32 x {T_STEPS}, stride={STRIDE})...")
    x_all, y_all = carregar_e_montar_patches_mfcc(
        base_mfcc_dir=base_mfcc_dir,
        classes=classes_ordenadas,
        file_ids=ids_gravacoes,
        feature_cols=feature_cols,
        label_map=label_map,
        t_steps=T_STEPS,
        stride=STRIDE,
    )
    print(f"Total de patches MFCC montados (shape={x_all.shape[1:]}): {len(y_all)}")

    # 2) Gera os 10 folds estratificados globais com divisão 70% / 20% / 10%
    splits = gerar_splits_estratificados_70_20_10(
        y_all=y_all,
        n_folds=N_FOLDS,
        seed=SEED,
    )

    accs_train_fold, accs_val_fold = [], []
    accs_fold, sps_fold, f1s_fold = [], [], []
    epocas_rodadas_fold, melhor_epoca_fold = [], []
    cms_norm_folds = []
    total_params = None

    tempo_total_inicio = time.time()

    for sp in splits:
        fold_num = sp["fold"]
        train_idx = sp["train_idx"]
        val_idx = sp["val_idx"]
        test_idx = sp["test_idx"]

        x_train, y_train = x_all[train_idx], y_all[train_idx]
        x_val, y_val = x_all[val_idx], y_all[val_idx]
        x_test, y_test = x_all[test_idx], y_all[test_idx]

        print(
            f"\n==================== FOLD {fold_num:02d}/{N_FOLDS} ====================\n"
            f"Patches -> Treino: {len(y_train)} ({len(y_train)/len(y_all)*100:.1f}%) | "
            f"Validação: {len(y_val)} ({len(y_val)/len(y_all)*100:.1f}%) | "
            f"Teste: {len(y_test)} ({len(y_test)/len(y_all)*100:.1f}%)"
        )

        # Padronização ajustada APENAS no treino do fold atual
        if USAR_PADRONIZACAO:
            x_train, x_val, x_test = padronizar_por_coeficiente(x_train, x_val, x_test)

        # Datasets e DataLoaders do fold
        generator_fold = torch.Generator()
        generator_fold.manual_seed(SEED + fold_num)

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator_fold,
        )
        val_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test)),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        # Novo modelo, perda e otimizador a cada fold
        torch.manual_seed(SEED + fold_num)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + fold_num)

        model = CompactMFCCCNN(
            num_classes=len(classes_ordenadas),
            drop2d_block2=DROP2D_B2,
            drop2d_block3=DROP2D_B3,
            drop_fc=DROP_FC,
        ).to(device)

        if total_params is None:
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Parâmetros treináveis da CNN compacta MFCC: {total_params:,}")

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        # Loop de treinamento do fold (até 200 épocas, Early Stopping patience = 10)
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

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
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

            # Validação (em mini-batches, modo eval)
            loss_val, acc_val, _, _ = avaliar_loader(model, val_loader, criterion, device)
            val_err.append(loss_val)
            val_acc.append(acc_val)

            # Early Stopping pela menor val_loss
            if loss_val < (best_val_loss - MIN_DELTA):
                best_val_loss = loss_val
                best_model_weights = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
                epochs_sem_melhora = 0
            else:
                epochs_sem_melhora += 1

            if (epoch + 1) % PRINT_EVERY == 0 or epoch == 0 or epochs_sem_melhora >= PATIENCE:
                print(
                    f"[Fold {fold_num:02d}] Epoch [{epoch+1}/{NUM_EPOCHS}] | "
                    f"Train Acc: {epoch_acc:.2f}% | Val Acc: {acc_val:.2f}% | "
                    f"Train Loss: {epoch_loss:.4f} | Val Loss: {loss_val:.4f} | "
                    f"Sem melhora: {epochs_sem_melhora}/{PATIENCE}"
                )

            if epochs_sem_melhora >= PATIENCE:
                print(
                    f"[Fold {fold_num:02d}] Early stopping acionado na época {epoch+1}. "
                    f"Melhor Val Loss: {best_val_loss:.4f} (época {best_epoch})."
                )
                break

        epocas_executadas = len(tr_err)
        epocas_rodadas_fold.append(epocas_executadas)
        melhor_epoca_fold.append(best_epoch)

        # Restaura os melhores pesos da validação
        model.load_state_dict(best_model_weights)

        if SALVAR_PESOS_POR_FOLD:
            torch.save(
                model.state_dict(),
                pasta_modelos / f"CompactMFCCCNN_Reg_T{T_STEPS}_fold_{fold_num:02d}.pth",
            )

        # Avaliação final na validação e no teste do fold
        train_acc_best = tr_acc[best_epoch - 1] if best_epoch > 0 else tr_acc[-1]
        _, acc_val_final, _, _ = avaliar_loader(model, val_loader, criterion, device)
        _, _, y_test_eval, pred_test = avaliar_loader(model, test_loader, criterion, device)

        acc_f, sp_f, f1_f = calcular_fom(
            y_test_eval, pred_test, len(classes_ordenadas)
        )

        accs_train_fold.append(train_acc_best)
        accs_val_fold.append(acc_val_final)
        accs_fold.append(acc_f)
        sps_fold.append(sp_f)
        f1s_fold.append(f1_f)

        cm_norm = confusion_matrix(
            y_test_eval,
            pred_test,
            labels=list(range(len(classes_ordenadas))),
            normalize="true",
        )
        cms_norm_folds.append(cm_norm)

        print(
            f"--> Resultado Fold {fold_num:02d} (Melhor Ep {best_epoch}/{epocas_executadas}): "
            f"Train ACC = {train_acc_best:.2f}% | Val ACC = {acc_val_final:.2f}% | "
            f"Teste ACC = {acc_f:.2f}% | SP = {sp_f:.2f}% | F1 = {f1_f:.2f}%"
        )

        # Curvas e matriz individualizada do fold
        export_trn(
            tr_err,
            val_err,
            pasta_curvas / f"loss_fold_{fold_num:02d}.png",
            "loss",
            title_extra=f" (CNN MFCC T={T_STEPS}) - Fold {fold_num:02d} (Best Ep: {best_epoch})",
        )
        export_trn(
            tr_acc,
            val_acc,
            pasta_curvas / f"acc_fold_{fold_num:02d}.png",
            "acc",
            title_extra=f" (CNN MFCC T={T_STEPS}) - Fold {fold_num:02d} (Best Ep: {best_epoch})",
        )
        plot_cm_individual(
            cm_norm,
            classes_ordenadas,
            f"Matriz de Confusão CNN MFCC T={T_STEPS} - Fold {fold_num:02d} (Ep {best_epoch}/{epocas_executadas} | ACC: {acc_f:.2f}%)",
            pasta_cm_folds / f"matriz_confusao_teste_fold_{fold_num:02d}.png",
        )

    tempo_total = time.time() - tempo_total_inicio

    # ==========================================================================
    # 5. CONSOLIDAÇÃO DAS FOM E MATRIZ DE CONFUSÃO (MÉDIA ± DESVIO PADRÃO)
    # ==========================================================================
    accs_tr_arr = np.array(accs_train_fold, dtype=np.float64)
    accs_val_arr = np.array(accs_val_fold, dtype=np.float64)
    accs_arr = np.array(accs_fold, dtype=np.float64)
    sps_arr = np.array(sps_fold, dtype=np.float64)
    f1s_arr = np.array(f1s_fold, dtype=np.float64)

    tr_mean, tr_std = float(np.mean(accs_tr_arr)), float(np.std(accs_tr_arr, ddof=1))
    val_mean, val_std = float(np.mean(accs_val_arr)), float(np.std(accs_val_arr, ddof=1))
    acc_mean, acc_std = float(np.mean(accs_arr)), float(np.std(accs_arr, ddof=1))
    sp_mean, sp_std = float(np.mean(sps_arr)), float(np.std(sps_arr, ddof=1))
    f1_mean, f1_std = float(np.mean(f1s_arr)), float(np.std(f1s_arr, ddof=1))

    # Matriz de confusão consolidada (Média ± Desvio Padrão por célula)
    cm_mean, cm_std = plot_cm_media_std(
        cms_norm_folds,
        classes_ordenadas,
        (
            f"Matriz de Confusão Resumo - Teste CNN MFCC T={T_STEPS} ({N_FOLDS}-Fold 70/20/10)\n"
            f"ACC: {acc_mean:.2f}% ± {acc_std:.2f}% | SP: {sp_mean:.2f}% ± {sp_std:.2f}% | F1: {f1_mean:.2f}% ± {f1_std:.2f}%"
        ),
        PASTA_SAIDA / "matriz_confusao_teste_media_std.png",
    )

    # Tabela por fold (CSV)
    df_metricas = pd.DataFrame(
        {
            "fold": list(range(1, N_FOLDS + 1)),
            "epocas_rodadas": epocas_rodadas_fold,
            "melhor_epoca": melhor_epoca_fold,
            "Train_ACC_best_pct": accs_tr_arr,
            "Val_ACC_best_pct": accs_val_arr,
            "ACC_pct": accs_arr,
            "SP_pct": sps_arr,
            "F1_pct": f1s_arr,
        }
    )
    df_metricas.to_csv(PASTA_SAIDA / "metricas_por_fold.csv", index=False)

    # Bloco textual da matriz de confusão média ± DP
    linhas_cm_txt = ["Matriz de Confusão Resumo - Média ± Desvio Padrão (%):"]
    cabecalho_cm = "Real\\Pred | " + " | ".join(f"{c:^17}" for c in classes_ordenadas)
    linhas_cm_txt.append(cabecalho_cm)
    linhas_cm_txt.append("-" * len(cabecalho_cm))
    for i, c_real in enumerate(classes_ordenadas):
        celulas = [
            f"{cm_mean[i, j]:6.2f} ± {cm_std[i, j]:5.2f}%"
            for j in range(len(classes_ordenadas))
        ]
        linhas_cm_txt.append(f"{c_real:^9} | " + " | ".join(f"{cel:^17}" for cel in celulas))

    resumo = (
        f"Tempo total ({N_FOLDS} folds): {tempo_total:.2f}s\n"
        f"Modelo: CompactMFCCCNN (16 -> 32 -> 64 + GAP -> 4) | Parâmetros: {total_params:,}\n"
        f"Entrada: Patch MFCC 2D (1 x 32 x {T_STEPS}) | Stride: {STRIDE} | Total patches: {len(y_all)}\n"
        f"Divisão: {N_FOLDS}-Fold Estratificado Global (70% treino / 20% validação / 10% teste por fold, seed={SEED})\n"
        f"Épocas máx./fold: {NUM_EPOCHS} | Early Stopping patience={PATIENCE}\n"
        f"Hiperparâmetros: Adam(lr={LEARNING_RATE}, wd={WEIGHT_DECAY}), batch={BATCH_SIZE}\n"
        f"Regularizações: PadronizaçãoCoef={USAR_PADRONIZACAO}, BatchNorm2d, Dropout2d={DROP2D_B2}/{DROP2D_B3}, GAP, DropoutFC={DROP_FC}\n"
        f"------------------------------------------------------------\n"
        f"Treino ACC (melhor época) (%):    {tr_mean:.2f} ± {tr_std:.2f}\n"
        f"Validação ACC (melhor época) (%): {val_mean:.2f} ± {val_std:.2f}\n"
        f"Teste ACC (%):                    {acc_mean:.2f} ± {acc_std:.2f}\n"
        f"Teste SP  (%):                    {sp_mean:.2f} ± {sp_std:.2f}\n"
        f"Teste F1  (%):                    {f1_mean:.2f} ± {f1_std:.2f}\n"
        f"------------------------------------------------------------\n"
        + "\n".join(linhas_cm_txt)
        + "\n"
    )

    with open(PASTA_SAIDA / "resumo_fom_10kfold.txt", "w", encoding="utf-8") as f:
        f.write(resumo)

    print("\n" + "=" * 68)
    print(resumo.strip())
    print("=" * 68)
    print(f"✅ Processo concluído. Resultados salvos em '{PASTA_SAIDA}'.")