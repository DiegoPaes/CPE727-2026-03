# -*- coding: utf-8 -*-
"""
Autoencoder Puro (AE) para compressão e reconstrução de LOFAR (512 bins):
- Arquitetura: 512 -> 128 -> h=32 -> 128 -> 512
- Sem normalização (sem StandardScaler e sem BatchNorm1d)
- Sem DAE (sem ruído na entrada), sem CAE (sem penalidade contrativa), sem Dropout e sem Weight Decay
- Proposta 1: avaliar fidelidade de reconstrução do sinal LOFAR original (MSE, RMSE, MAE, R², SNR)
- Proposta 2: avaliar compressão/armazenamento em espaço latente h=32 (16:1 + peso do decoder)
- Exporta em ordem:
    1) Database/AE_LOFAR/<classe>/AE_LOFAR_<classe>_<id>.csv
    2) Database/AE_h/<classe>/AEh_<classe>_<id>.csv
"""

import copy
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# 1. DEFINIÇÃO DO MODELO: AUTOENCODER PURO (512 -> 128 -> 32 -> 128 -> 512)
# ==============================================================================
class LOFAR_AE_Puro(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 128,
        latent_dim: int = 32,
    ):
        super().__init__()

        # --- Encoder (sem BatchNorm, sem Dropout, gargalo linear para máxima fidelidade) ---
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, latent_dim),
        )

        # --- Decoder (saída linear direta na escala original do LOFAR) ---
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        x_hat = self.decode(h)
        return x_hat, h


# ==============================================================================
# 2. FUNÇÕES AUXILIARES DE LEITURA, MÉTRICAS, INFERÊNCIA E PLOTAGEM
# ==============================================================================
def localizar_csv_lofar(base_lofar_dir: Path, class_id: str, fid: int) -> Path:
    for nome in (f"LOFAR_{class_id}_{fid}.csv", f"LOFAR_{class_id}_{fid}.CSV"):
        caminho = base_lofar_dir / class_id / nome
        if caminho.exists():
            return caminho
    raise FileNotFoundError(
        f"Arquivo não encontrado: {base_lofar_dir / class_id / f'LOFAR_{class_id}_{fid}.csv'}"
    )


def carregar_todos_arquivos_em_ordem(
    base_lofar_dir: Path,
    classes: list[str],
    file_ids: list[int],
    feature_cols: list[str],
) -> list[dict]:
    """
    Lê todos os CSVs na ordem A..D e 1..10 na escala original (sem normalização),
    preservando ordem, file_id, class_id e tamanho original em disco.
    """
    registros = []
    for class_id in classes:
        for fid in file_ids:
            caminho = localizar_csv_lofar(base_lofar_dir, class_id, fid)
            df = pd.read_csv(caminho)

            for col in feature_cols:
                if col not in df.columns:
                    raise KeyError(f"Coluna '{col}' não encontrada em {caminho}")

            x = df[feature_cols].to_numpy(dtype=np.float32)
            file_id_col = df["file_id"].to_numpy() if "file_id" in df.columns else np.full(len(df), fid)
            class_id_col = df["class_id"].to_numpy() if "class_id" in df.columns else np.full(len(df), class_id)

            registros.append(
                {
                    "class_id": class_id,
                    "fid": fid,
                    "x": x,
                    "file_id_col": file_id_col,
                    "class_id_col": class_id_col,
                    "bytes_orig": caminho.stat().st_size,
                }
            )
            print(f"Lido: {caminho.name} -> {x.shape}")

    return registros


@torch.no_grad()
def inferir_em_batches(
    model: LOFAR_AE_Puro,
    x_raw: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Passa os dados originais pela rede em mini-batches e retorna (x_hat, h)."""
    model.eval()
    n = len(x_raw)
    x_hat_list = []
    h_list = []

    for i in range(0, n, batch_size):
        xb = torch.tensor(x_raw[i : i + batch_size], dtype=torch.float32, device=device)
        x_hat_b, h_b = model(xb)
        x_hat_list.append(x_hat_b.cpu().numpy())
        h_list.append(h_b.cpu().numpy())

    return np.vstack(x_hat_list), np.vstack(h_list)


def calcular_metricas_reconstrucao(x_true: np.ndarray, x_pred: np.ndarray) -> dict[str, float]:
    """Calcula métricas de fidelidade de reconstrução na escala original do LOFAR."""
    erro = x_true.astype(np.float64) - x_pred.astype(np.float64)
    mse = float(np.mean(erro ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(erro)))

    ss_res = float(np.sum(erro ** 2))
    media_bins = np.mean(x_true.astype(np.float64), axis=0, keepdims=True)
    ss_tot = float(np.sum((x_true.astype(np.float64) - media_bins) ** 2))
    r2 = 1.0 - (ss_res / (ss_tot + 1e-12))

    energia_sinal = float(np.sum(x_true.astype(np.float64) ** 2))
    snr_db = float(10.0 * np.log10((energia_sinal + 1e-12) / (ss_res + 1e-12)))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "snr_db": snr_db,
    }


def plotar_curvas_loss(tr_loss, val_loss, caminho_fig: Path):
    plt.figure(figsize=(10, 5))
    epocas = range(1, len(tr_loss) + 1)
    plt.plot(epocas, tr_loss, label="Treino (MSE)")
    plt.plot(epocas, val_loss, label="Validação (MSE)")
    plt.xlabel("Época")
    plt.ylabel("MSE (escala original LOFAR)")
    plt.title("Curva de Treinamento e Validação - Autoencoder Puro (512 -> 128 -> 32 -> 128 -> 512)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho_fig, dpi=300)
    plt.close()


def plotar_comparacao_reconstrucao(
    x_orig: np.ndarray,
    x_recon: np.ndarray,
    caminho_fig: Path,
):
    """Compara 1 janela espectral (512 bins): Original vs. Reconstruído + resíduo."""
    bins = np.arange(x_orig.shape[0])
    residuo = x_orig - x_recon

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    axes[0].plot(bins, x_orig, label="LOFAR Original", linewidth=1.2)
    axes[0].plot(bins, x_recon, label="LOFAR Reconstruído (AE Puro, h=32)", linewidth=1.3, linestyle="--")
    axes[0].set_ylabel("Amplitude LOFAR")
    axes[0].set_title("Exemplo de Reconstrução Espectral - AE Puro sem Normalização (1 janela)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(bins, residuo, color="crimson", linewidth=1.0, label="Erro (Original - Reconstruído)")
    axes[1].axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axes[1].set_xlabel("Bin de Frequência (0..511)")
    axes[1].set_ylabel("Resíduo")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(caminho_fig, dpi=300)
    plt.close(fig)


# ==============================================================================
# 3. PIPELINE PRINCIPAL
# ==============================================================================
if __name__ == "__main__":
    # --- CONFIGURAÇÕES PRINCIPAIS ---
    SEED = 42
    NUM_EPOCHS = 100
    BATCH_SIZE = 256
    LEARNING_RATE = 1e-3
    PATIENCE = 10
    MIN_DELTA = 1e-6
    PRINT_EVERY = 5

    # "todos_arquivos"  -> empilha 1..10 e separa 10% só para monitorar val_loss
    # "sem_leakage_1a7" -> treina AE apenas em 1..7 e valida em 8..9
    MODO_TREINO = "todos_arquivos"

    # --- CAMINHOS ---
    DATABASE_DIR = Path(
        r"C:\Users\Bem-Vindo\Desktop\Acustica\Doutorado\Disciplinas"
        r"\Aprendizado_Profundo_Natanael\Trabalho_ML\Database"
    )
    DIR_LOFAR_IN = DATABASE_DIR / "LOFAR"
    DIR_AE_LOFAR_OUT = DATABASE_DIR / "AE_LOFAR"
    DIR_AE_H_OUT = DATABASE_DIR / "AE_h"
    DIR_RESULTADOS = Path("resultados_ae_puro_512_128_32")
    # ----------------

    # Reprodutibilidade
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executando AE Puro em: {device}")

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    classes = ["A", "B", "C", "D"]
    file_ids = list(range(1, 11))
    feature_cols = [f"feature_{i}" for i in range(512)]
    latent_cols = [f"h_{i}" for i in range(32)]  # Troque para feature_{i} se quiser idêntico ao MFCC

    # 1) Leitura em ordem de todos os 40 arquivos (SEM normalização)
    print("\n--- 1. Lendo arquivos LOFAR em ordem (escala original) ---")
    registros = carregar_todos_arquivos_em_ordem(DIR_LOFAR_IN, classes, file_ids, feature_cols)

    # 2) Preparação dos conjuntos de treino e validação (dados brutos, sem StandardScaler)
    if MODO_TREINO == "todos_arquivos":
        x_all = np.vstack([r["x"] for r in registros])
        x_train, x_val = train_test_split(
            x_all, test_size=0.10, random_state=SEED, shuffle=True
        )
    elif MODO_TREINO == "sem_leakage_1a7":
        x_train = np.vstack([r["x"] for r in registros if r["fid"] <= 7])
        x_val = np.vstack([r["x"] for r in registros if r["fid"] in (8, 9)])
    else:
        raise ValueError("MODO_TREINO deve ser 'todos_arquivos' ou 'sem_leakage_1a7'.")

    print(
        f"\nModo de treino: {MODO_TREINO} | "
        f"Amostras treino: {len(x_train)} | Validação: {len(x_val)} | "
        f"Faixa LOFAR treino: [{x_train.min():.4f}, {x_train.max():.4f}]"
    )

    train_dataset = TensorDataset(torch.from_numpy(x_train))
    val_dataset = TensorDataset(torch.from_numpy(x_val))

    gen_shuffle = torch.Generator()
    gen_shuffle.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=gen_shuffle,
        drop_last=False,
    )
    val_loader = DataLoader(val_dataset, batch_size=1024, shuffle=False)

    # 3) Modelo, perda e otimizador (SEM Weight Decay, SEM DAE, SEM CAE)
    model = LOFAR_AE_Puro(
        input_dim=512,
        hidden_dim=128,
        latent_dim=32,
    ).to(device)

    mse_criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    # 4) Loop de treinamento
    print("\n--- 2. Iniciando treinamento do Autoencoder Puro ---")
    tr_mse_hist, val_mse_hist = [], []
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    sem_melhora = 0

    t0 = time.time()

    for epoch in range(NUM_EPOCHS):
        model.train()
        sum_mse = 0.0
        n_train = 0

        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device)

            optimizer.zero_grad()
            x_hat, _ = model(x_batch)
            loss = mse_criterion(x_hat, x_batch)

            loss.backward()
            optimizer.step()

            bs = x_batch.size(0)
            sum_mse += loss.item() * bs
            n_train += bs

        epoch_mse = sum_mse / n_train

        # Validação
        model.eval()
        val_sum = 0.0
        n_val = 0
        with torch.no_grad():
            for (xv,) in val_loader:
                xv = xv.to(device)
                xv_hat, _ = model(xv)
                val_sum += mse_criterion(xv_hat, xv).item() * xv.size(0)
                n_val += xv.size(0)

        epoch_val_mse = val_sum / n_val
        scheduler.step(epoch_val_mse)

        tr_mse_hist.append(epoch_mse)
        val_mse_hist.append(epoch_val_mse)

        if epoch_val_mse < (best_val_loss - MIN_DELTA):
            best_val_loss = epoch_val_mse
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            sem_melhora = 0
        else:
            sem_melhora += 1

        if (epoch + 1) % PRINT_EVERY == 0 or epoch == 0 or sem_melhora >= PATIENCE:
            lr_atual = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch [{epoch+1:3d}/{NUM_EPOCHS}] | "
                f"Train MSE: {epoch_mse:.6f} | "
                f"Val MSE: {epoch_val_mse:.6f} | "
                f"LR: {lr_atual:.1e} | Sem melhora: {sem_melhora}/{PATIENCE}"
            )

        if sem_melhora >= PATIENCE:
            print(
                f"\nEarly stopping na época {epoch+1}. "
                f"Melhor Val MSE: {best_val_loss:.6f} (época {best_epoch})."
            )
            break

    tempo_treino = time.time() - t0
    model.load_state_dict(best_weights)

    # Avaliação de fidelidade na validação (Proposta 1)
    x_val_recon, _ = inferir_em_batches(model, x_val, device, batch_size=1024)
    metricas_val = calcular_metricas_reconstrucao(x_val, x_val_recon)

    # Salva modelo completo, decoder isolado (necessário para descompressão) e gráficos
    caminho_ae_pth = DIR_RESULTADOS / "LOFAR_AE_PURO_512_128_32.pth"
    caminho_dec_pth = DIR_RESULTADOS / "LOFAR_AE_DECODER_32_128_512.pth"
    torch.save(model.state_dict(), caminho_ae_pth)
    torch.save(model.decoder.state_dict(), caminho_dec_pth)

    plotar_curvas_loss(tr_mse_hist, val_mse_hist, DIR_RESULTADOS / "loss_ae_puro.png")
    plotar_comparacao_reconstrucao(
        x_val[0],
        x_val_recon[0],
        DIR_RESULTADOS / "exemplo_reconstrucao_ae_lofar.png",
    )

    # 5) Criação das pastas e exportação dos arquivos em ordem
    print("\n--- 3. Reconstruindo LOFAR (AE_LOFAR) e extraindo espaço latente (AE_h) ---")
    for c in classes:
        (DIR_AE_LOFAR_OUT / c).mkdir(parents=True, exist_ok=True)
        (DIR_AE_H_OUT / c).mkdir(parents=True, exist_ok=True)

    bytes_lofar_orig_total = 0
    bytes_ae_h_total = 0
    bytes_ae_lofar_total = 0

    for reg in registros:
        class_id = reg["class_id"]
        fid = reg["fid"]
        x_raw = reg["x"]

        x_hat_final, h_vec = inferir_em_batches(model, x_raw, device, batch_size=1024)

        # --- Salvar AE_LOFAR_<classe>_<id>.csv ---
        df_recon = pd.DataFrame(x_hat_final.astype(np.float32), columns=feature_cols)
        df_recon["file_id"] = reg["file_id_col"]
        df_recon["class_id"] = reg["class_id_col"]
        out_recon = DIR_AE_LOFAR_OUT / class_id / f"AE_LOFAR_{class_id}_{fid}.csv"
        df_recon.to_csv(out_recon, index=False)

        # --- Salvar AEh_<classe>_<id>.csv ---
        df_h = pd.DataFrame(h_vec.astype(np.float32), columns=latent_cols)
        df_h["file_id"] = reg["file_id_col"]
        df_h["class_id"] = reg["class_id_col"]
        out_h = DIR_AE_H_OUT / class_id / f"AEh_{class_id}_{fid}.csv"
        df_h.to_csv(out_h, index=False)

        bytes_lofar_orig_total += reg["bytes_orig"]
        bytes_ae_lofar_total += out_recon.stat().st_size
        bytes_ae_h_total += out_h.stat().st_size

        print(f"Salvos: {out_recon.name} {x_hat_final.shape} | {out_h.name} {h_vec.shape}")

    # 6) Comparativo real de armazenamento (Proposta 2)
    bytes_decoder = caminho_dec_pth.stat().st_size
    mb_orig = bytes_lofar_orig_total / (1024 ** 2)
    mb_h = bytes_ae_h_total / (1024 ** 2)
    mb_dec = bytes_decoder / (1024 ** 2)
    mb_comprimido_total = mb_h + mb_dec
    reducao_pct = (1.0 - (mb_comprimido_total / mb_orig)) * 100.0 if mb_orig > 0 else 0.0
    razao_comp = mb_orig / mb_comprimido_total if mb_comprimido_total > 0 else 0.0

    resumo = (
        f"================ RESUMO AUTOENCODER PURO ================\n"
        f"Arquitetura: 512 -> 128 -> h=32 (linear) -> 128 -> 512\n"
        f"Normalização: Nenhuma | DAE: Não | CAE: Não | Weight Decay: 0.0\n"
        f"Modo de treino: {MODO_TREINO}\n"
        f"Tempo de treino: {tempo_treino:.2f}s\n"
        f"Épocas executadas: {len(tr_mse_hist)}/{NUM_EPOCHS} | Melhor época: {best_epoch}\n"
        f"---------------------------------------------------------\n"
        f"[Proposta 1 - Fidelidade de Reconstrução na Validação]\n"
        f"  MSE   : {metricas_val['mse']:.6f}\n"
        f"  RMSE  : {metricas_val['rmse']:.6f}\n"
        f"  MAE   : {metricas_val['mae']:.6f}\n"
        f"  R²    : {metricas_val['r2']:.4f} ({metricas_val['r2'] * 100:.2f}% da variância explicada)\n"
        f"  SNR   : {metricas_val['snr_db']:.2f} dB\n"
        f"---------------------------------------------------------\n"
        f"[Proposta 2 - Armazenamento em Disco (40 arquivos CSV)]\n"
        f"  LOFAR original (512 bins) : {mb_orig:.2f} MB\n"
        f"  AE_h (32 dims)            : {mb_h:.2f} MB\n"
        f"  Decoder (.pth fixo)       : {mb_dec:.3f} MB ({bytes_decoder / 1024:.1f} KB)\n"
        f"  Total comprimido (h + dec): {mb_comprimido_total:.2f} MB\n"
        f"  Redução efetiva em disco  : {reducao_pct:.2f}% (razão {razao_comp:.2f}x)\n"
        f"=========================================================\n"
    )

    with open(DIR_RESULTADOS / "resumo_treino.txt", "w", encoding="utf-8") as f:
        f.write(resumo)

    print("\n" + resumo)
    print(f"- Reconstruções salvas em:  {DIR_AE_LOFAR_OUT}")
    print(f"- Espaços latentes em:      {DIR_AE_H_OUT}")
    print(f"- Gráficos e pesos em:      {DIR_RESULTADOS.resolve()}")