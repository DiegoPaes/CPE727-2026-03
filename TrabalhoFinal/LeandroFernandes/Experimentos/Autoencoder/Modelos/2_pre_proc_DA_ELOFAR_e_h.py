# -*- coding: utf-8 -*-
"""
Denoising + Contractive Autoencoder (DAE + CAE) para LOFAR (512 bins):
- Arquitetura: 512 -> 128 -> h=32 -> 128 -> 512
- Shuffle reprodutível com permutação diferente a cada época (seed = 42)
- Ruído branco gaussiano dinâmico na entrada durante o treino (DAE)
- Penalidade contrativa na camada latente h (CAE)
- Regularização: BatchNorm1d nas camadas de 128 + Weight Decay (1e-4)
- Exporta em ordem:
    1) Database/DAE_LOFAR/<classe>/DAE_LOFAR_<classe>_<id>.csv
    2) Database/DAE_h/<classe>/DAEh_<classe>_<id>.csv
"""

import copy
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# 1. DEFINIÇÃO DO MODELO: DAE + CAE (512 -> 128 -> 32 -> 128 -> 512)
# ==============================================================================
class LOFAR_DAE_CAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        dropout_enc: float = 0.0,
    ):
        super().__init__()

        # --- Encoder ---
        self.enc_fc1 = nn.Linear(input_dim, hidden_dim)
        self.enc_bn1 = nn.BatchNorm1d(hidden_dim)
        self.enc_act1 = nn.LeakyReLU(0.1)
        self.enc_drop1 = nn.Dropout(p=dropout_enc)

        # Gargalo h = 32 com Tanh (suave e limitado em (-1, 1) para CAE e MLP posterior)
        self.enc_fc2 = nn.Linear(hidden_dim, latent_dim)
        self.latent_act = nn.Tanh()

        # --- Decoder ---
        self.dec_fc1 = nn.Linear(latent_dim, hidden_dim)
        self.dec_bn1 = nn.BatchNorm1d(hidden_dim)
        self.dec_act1 = nn.LeakyReLU(0.1)

        # Saída linear pura para reconstruir valores padronizados (positivos e negativos)
        self.dec_fc2 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc_drop1(self.enc_act1(self.enc_bn1(self.enc_fc1(x))))
        h = self.latent_act(self.enc_fc2(z))
        return h

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        z = self.dec_act1(self.dec_bn1(self.dec_fc1(h)))
        x_hat = self.dec_fc2(z)
        return x_hat

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        x_hat = self.decode(h)
        return x_hat, h

    def contractive_penalty(self, h: torch.Tensor) -> torch.Tensor:
        """
        Penalidade contrativa (norma de Frobenius ao quadrado da Jacobiana
        da camada latente h = tanh(W2 * z + b2) em relação à sua entrada z):
            ||J_h||_F^2 = sum_j (1 - h_j^2)^2 * sum_i (W2_ji)^2
        """
        dh = 1.0 - h.pow(2)  # Derivada de tanh(u)
        w2_sq_sum = torch.sum(self.enc_fc2.weight.pow(2), dim=1)  # shape: [latent_dim]
        penalty_per_sample = torch.sum(dh.pow(2) * w2_sq_sum.unsqueeze(0), dim=1)
        return torch.mean(penalty_per_sample)


# ==============================================================================
# 2. FUNÇÕES AUXILIARES DE LEITURA, INFERÊNCIA E EXPORTAÇÃO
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
    Lê todos os CSVs na ordem A..D e 1..10, armazenando apenas float32 em memória
    para economizar RAM e preservar a ordem exata de cada arquivo.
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
                }
            )
            print(f"Lido: {caminho.name} -> {x.shape}")

    return registros


@torch.no_grad()
def inferir_em_batches(
    model: LOFAR_DAE_CAE,
    x_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Passa os dados limpos (sem ruído) pela rede em mini-batches e retorna (x_hat, h)."""
    model.eval()
    n = len(x_scaled)
    x_hat_list = []
    h_list = []

    for i in range(0, n, batch_size):
        xb = torch.tensor(x_scaled[i : i + batch_size], dtype=torch.float32, device=device)
        x_hat_b, h_b = model(xb)
        x_hat_list.append(x_hat_b.cpu().numpy())
        h_list.append(h_b.cpu().numpy())

    return np.vstack(x_hat_list), np.vstack(h_list)


def plotar_curvas_loss(tr_loss, val_loss, caminho_fig: Path):
    plt.figure(figsize=(10, 5))
    epocas = range(1, len(tr_loss) + 1)
    plt.plot(epocas, tr_loss, label="Treino (MSE + CAE)")
    plt.plot(epocas, val_loss, label="Validação (MSE limpo)")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.title("Curva de Treinamento e Validação - DAE + CAE")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho_fig, dpi=300)
    plt.close()


def plotar_comparacao_reconstrucao(
    x_orig: np.ndarray,
    x_noisy_orig_scale: np.ndarray,
    x_recon: np.ndarray,
    caminho_fig: Path,
):
    """Compara um vetor espectral (512 bins) original, ruidoso e reconstruído."""
    plt.figure(figsize=(12, 4.5))
    bins = np.arange(x_orig.shape[0])
    plt.plot(bins, x_noisy_orig_scale, label="Entrada com Ruído", alpha=0.35, linewidth=0.9)
    plt.plot(bins, x_orig, label="LOFAR Original", linewidth=1.3)
    plt.plot(bins, x_recon, label="LOFAR Reconstruído (DAE+CAE)", linewidth=1.3, linestyle="--")
    plt.xlabel("Bin de Frequência (0..511)")
    plt.ylabel("Amplitude LOFAR")
    plt.title("Exemplo de Reconstrução Espectral - LOFAR (1 janela)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho_fig, dpi=300)
    plt.close()


# ==============================================================================
# 3. PIPELINE PRINCIPAL
# ==============================================================================
if __name__ == "__main__":
    # --- CONFIGURAÇÕES PRINCIPAIS ---
    SEED = 42
    NUM_EPOCHS = 100
    BATCH_SIZE = 256
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    DROPOUT_ENC = 0.0          # DAE já regulariza via ruído; teste 0.1 se houver overfitting
    NOISE_STD = 0.20           # Intensidade do ruído branco gaussiano (em dados padronizados)
    CAE_LAMBDA = 1e-4          # Peso da penalidade contrativa (0.0 desliga o CAE e deixa só DAE)
    PATIENCE = 10
    MIN_DELTA = 1e-5
    PRINT_EVERY = 5

    # "todos_arquivos"  -> empilha 1..10 (como pedido) e separa 10% só para monitorar val_loss
    # "sem_leakage_1a7" -> ajusta scaler e treina AE apenas em 1..7, validando em 8..9
    MODO_TREINO = "todos_arquivos"

    # True: salva DAE_LOFAR na escala original dos CSVs (recomendado)
    # False: salva DAE_LOFAR já padronizado (média 0, desvio 1)
    DESNORMALIZAR_RECONSTRUCAO = True

    # --- CAMINHOS ---
    DATABASE_DIR = Path(
        r"C:\Users\Bem-Vindo\Desktop\Acustica\Doutorado\Disciplinas"
        r"\Aprendizado_Profundo_Natanael\Trabalho_ML\Database"
    )
    DIR_LOFAR_IN = DATABASE_DIR / "LOFAR"
    DIR_DAE_LOFAR_OUT = DATABASE_DIR / "DAE_LOFAR"
    DIR_DAE_H_OUT = DATABASE_DIR / "DAE_h"
    DIR_RESULTADOS = Path("resultados_dae_cae_512_128_32")
    # ----------------

    # Reprodutibilidade
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executando em: {device}")

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    classes = ["A", "B", "C", "D"]
    file_ids = list(range(1, 11))
    feature_cols = [f"feature_{i}" for i in range(512)]
    latent_cols = [f"h_{i}" for i in range(32)]

    # 1) Leitura em ordem de todos os 40 arquivos
    print("\n--- 1. Lendo arquivos LOFAR em ordem ---")
    registros = carregar_todos_arquivos_em_ordem(DIR_LOFAR_IN, classes, file_ids, feature_cols)

    # 2) Preparação dos conjuntos de treino e validação
    if MODO_TREINO == "todos_arquivos":
        x_all = np.vstack([r["x"] for r in registros])
        x_train_raw, x_val_raw = train_test_split(
            x_all, test_size=0.10, random_state=SEED, shuffle=True
        )
    elif MODO_TREINO == "sem_leakage_1a7":
        x_train_raw = np.vstack([r["x"] for r in registros if r["fid"] <= 7])
        x_val_raw = np.vstack([r["x"] for r in registros if r["fid"] in (8, 9)])
    else:
        raise ValueError("MODO_TREINO deve ser 'todos_arquivos' ou 'sem_leakage_1a7'.")

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw).astype(np.float32)
    x_val = scaler.transform(x_val_raw).astype(np.float32)

    print(
        f"\nModo de treino: {MODO_TREINO} | "
        f"Amostras treino: {len(x_train)} | Validação: {len(x_val)}"
    )

    # DataLoader: shuffle=True com generator inicializado na seed 42 gera
    # uma permutação diferente e reprodutível a cada época.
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

    # 3) Modelo, perda e otimizador
    model = LOFAR_DAE_CAE(
        input_dim=512,
        hidden_dim=128,
        latent_dim=32,
        dropout_enc=DROPOUT_ENC,
    ).to(device)

    mse_criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    # 4) Loop de treinamento
    print("\n--- 2. Iniciando treinamento do DAE + CAE ---")
    tr_total_hist, tr_mse_hist, tr_cae_hist, val_mse_hist = [], [], [], []
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    sem_melhora = 0

    t0 = time.time()

    for epoch in range(NUM_EPOCHS):
        # Gerador de ruído reprodutível e diferente a cada época
        gen_noise = torch.Generator(device=device)
        gen_noise.manual_seed(SEED + epoch)

        model.train()
        sum_total = 0.0
        sum_mse = 0.0
        sum_cae = 0.0
        n_train = 0

        for (x_clean,) in train_loader:
            x_clean = x_clean.to(device)

            # Ruído branco gaussiano aditivo apenas na entrada de treino
            noise = torch.randn(x_clean.shape, generator=gen_noise, device=device) * NOISE_STD
            x_noisy = x_clean + noise

            optimizer.zero_grad()
            x_hat, h = model(x_noisy)

            loss_mse = mse_criterion(x_hat, x_clean)
            if CAE_LAMBDA > 0.0:
                loss_cae = model.contractive_penalty(h)
                loss = loss_mse + CAE_LAMBDA * loss_cae
            else:
                loss_cae = torch.tensor(0.0, device=device)
                loss = loss_mse

            loss.backward()
            optimizer.step()

            bs = x_clean.size(0)
            sum_total += loss.item() * bs
            sum_mse += loss_mse.item() * bs
            sum_cae += loss_cae.item() * bs
            n_train += bs

        epoch_total = sum_total / n_train
        epoch_mse = sum_mse / n_train
        epoch_cae = sum_cae / n_train

        # Validação com entrada limpa (avalia fidelidade de reconstrução)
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

        tr_total_hist.append(epoch_total)
        tr_mse_hist.append(epoch_mse)
        tr_cae_hist.append(epoch_cae)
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
                f"Train Total: {epoch_total:.5f} (MSE: {epoch_mse:.5f} | CAE: {epoch_cae:.5f}) | "
                f"Val MSE: {epoch_val_mse:.5f} | LR: {lr_atual:.1e} | Sem melhora: {sem_melhora}/{PATIENCE}"
            )

        if sem_melhora >= PATIENCE:
            print(
                f"\nEarly stopping na época {epoch+1}. "
                f"Melhor Val MSE: {best_val_loss:.5f} (época {best_epoch})."
            )
            break

    tempo_treino = time.time() - t0
    model.load_state_dict(best_weights)

    # Salva modelo, scaler e gráficos de diagnóstico
    torch.save(model.state_dict(), DIR_RESULTADOS / "LOFAR_DAE_CAE_512_128_32.pth")
    np.savez(DIR_RESULTADOS / "scaler_params.npz", mean=scaler.mean_, scale=scaler.scale_)
    plotar_curvas_loss(tr_total_hist, val_mse_hist, DIR_RESULTADOS / "loss_dae_cae.png")

    # Exemplo visual de reconstrução com ruído na 1ª amostra da validação
    amostra_scaled = x_val[0:1]
    amostra_noisy_scaled = amostra_scaled + np.random.normal(0.0, NOISE_STD, amostra_scaled.shape).astype(np.float32)
    amostra_recon_scaled, _ = inferir_em_batches(model, amostra_noisy_scaled, device, batch_size=1)
    plotar_comparacao_reconstrucao(
        scaler.inverse_transform(amostra_scaled)[0],
        scaler.inverse_transform(amostra_noisy_scaled)[0],
        scaler.inverse_transform(amostra_recon_scaled)[0],
        DIR_RESULTADOS / "exemplo_reconstrucao_lofar.png",
    )

    with open(DIR_RESULTADOS / "resumo_treino.txt", "w", encoding="utf-8") as f:
        f.write(f"Tempo de treino: {tempo_treino:.2f}s\n")
        f.write(f"Modo de treino: {MODO_TREINO}\n")
        f.write(f"Épocas executadas: {len(tr_total_hist)}/{NUM_EPOCHS} | Melhor época: {best_epoch}\n")
        f.write(f"Melhor Val MSE: {best_val_loss:.6f}\n")
        f.write(f"NOISE_STD: {NOISE_STD} | CAE_LAMBDA: {CAE_LAMBDA}\n")
        f.write(f"WEIGHT_DECAY: {WEIGHT_DECAY} | DROPOUT_ENC: {DROPOUT_ENC}\n")

    # 5) Criação das pastas e exportação dos arquivos em ordem
    print("\n--- 3. Reconstruindo LOFAR e extraindo espaço latente h em ordem ---")
    for c in classes:
        (DIR_DAE_LOFAR_OUT / c).mkdir(parents=True, exist_ok=True)
        (DIR_DAE_H_OUT / c).mkdir(parents=True, exist_ok=True)

    for reg in registros:
        class_id = reg["class_id"]
        fid = reg["fid"]
        x_scaled = scaler.transform(reg["x"]).astype(np.float32)

        x_hat_scaled, h_vec = inferir_em_batches(model, x_scaled, device, batch_size=1024)

        if DESNORMALIZAR_RECONSTRUCAO:
            x_hat_final = scaler.inverse_transform(x_hat_scaled).astype(np.float32)
        else:
            x_hat_final = x_hat_scaled.astype(np.float32)

        # --- Salvar DAE_LOFAR_<classe>_<id>.csv ---
        df_recon = pd.DataFrame(x_hat_final, columns=feature_cols)
        df_recon["file_id"] = reg["file_id_col"]
        df_recon["class_id"] = reg["class_id_col"]
        out_recon = DIR_DAE_LOFAR_OUT / class_id / f"DAE_LOFAR_{class_id}_{fid}.csv"
        df_recon.to_csv(out_recon, index=False)

        # --- Salvar DAEh_<classe>_<id>.csv ---
        df_h = pd.DataFrame(h_vec.astype(np.float32), columns=latent_cols)
        df_h["file_id"] = reg["file_id_col"]
        df_h["class_id"] = reg["class_id_col"]
        out_h = DIR_DAE_H_OUT / class_id / f"DAEh_{class_id}_{fid}.csv"
        df_h.to_csv(out_h, index=False)

        print(f"Salvos: {out_recon.name} {x_hat_final.shape} | {out_h.name} {h_vec.shape}")

    print(
        f"\nConcluído em {tempo_treino:.2f}s de treino.\n"
        f"- Reconstruções salvas em: {DIR_DAE_LOFAR_OUT}\n"
        f"- Espaços latentes salvos em: {DIR_DAE_H_OUT}\n"
        f"- Gráficos e modelo salvos em: {DIR_RESULTADOS.resolve()}"
    )