# -*- coding: utf-8 -*-
"""
Geração em lote de:
1) AElofargrama (até 2 kHz e completo) a partir de Database/AE_LOFAR/<A..D>
   -> salvo em Database/AE_LOFARGRAMA/<A..D>/{2k, completo}
2) (Opcional) AE_hgrama (32 dimensões latentes) a partir de Database/AE_h/<A..D>
   -> salvo em Database/AE_hgrama/<A..D>

Padrão visual idêntico ao pipeline original: pcolormesh + cmap='jet'.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================================
# 1. FUNÇÕES AUXILIARES DE LEITURA E ORDENAÇÃO
# ==============================================================================
def chave_ordenacao_numerica(caminho: Path):
    """Ordena arquivos naturalmente: *_1.csv, *_2.csv, ..., *_10.csv."""
    numeros = re.findall(r"\d+", caminho.stem)
    return (caminho.parent.name.lower(), int(numeros[-1]) if numeros else 0, caminho.name.lower())


def carregar_matriz_csv(caminho_csv: Path, n_esperado: int | None = None) -> tuple[np.ndarray, list[str]]:
    """
    Lê um CSV de features (LOFAR ou h) e extrai automaticamente as colunas numéricas
    de atributos ('feature_0..N-1' ou 'h_0..N-1'), ignorando 'file_id' e 'class_id'.
    """
    df = pd.read_csv(caminho_csv)

    cols_feature = [c for c in df.columns if c.startswith("feature_")]
    cols_h = [c for c in df.columns if c.startswith("h_")]

    if cols_feature:
        cols = sorted(cols_feature, key=lambda c: int(c.split("_")[-1]))
    elif cols_h:
        cols = sorted(cols_h, key=lambda c: int(c.split("_")[-1]))
    else:
        cols = [c for c in df.columns if c not in ("file_id", "class_id")]

    if n_esperado is not None and len(cols) != n_esperado:
        raise ValueError(
            f"Esperadas {n_esperado} colunas de features em {caminho_csv.name}, "
            f"mas encontradas {len(cols)}."
        )

    matriz = df[cols].to_numpy(dtype=np.float32)
    return matriz, cols


def reconstruir_eixos_lofar(
    n_janelas: int,
    n_bins: int = 512,
    fs_original: float = 48000.0,
    dec_rate: int = 3,
    n_pts_fft: int = 1024,
    n_overlap: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Reconstrói os vetores de frequência (bins positivos sem DC) e tempo (s)
    correspondentes à função lofar_de_sinal_decimado / scipy.signal.spectrogram.
    """
    fs_eff = fs_original / dec_rate
    freqs_rfft = np.fft.rfftfreq(n_pts_fft, d=1.0 / fs_eff)
    freqs = freqs_rfft[1 : n_bins + 1]  # 512 bins positivos sem DC (15.625 Hz .. 8000 Hz)

    hop = n_pts_fft - n_overlap
    tempos = (np.arange(n_janelas, dtype=np.float64) + 0.5) * (hop / fs_eff)
    return freqs, tempos, fs_eff


# ==============================================================================
# 2. FUNÇÕES DE PLOTAGEM (MESMO PADRÃO DE CORES 'jet')
# ==============================================================================
def plot_ae_lofargrama(
    lofar_map: np.ndarray,
    freqs: np.ndarray,
    tempos: np.ndarray,
    titulo: str = "AElofargrama",
    f_max: float | None = None,
    percentil_vmax: float = 99.5,
    caminho_salvar: str | Path | None = None,
    dpi: int = 150,
    mostrar: bool = False,
):
    """
    Plota AElofargrama no mesmo padrão do LOFARgrama original:
    - Eixo X: Frequência (Hz) | Eixo Y: Tempo (s)
    - Colormap: 'jet', vmin=0.0, vmax=percentil 99.5
    """
    vmin = 0.0
    vmax = float(np.percentile(lofar_map, percentil_vmax))
    if vmax <= vmin:
        vmax = float(np.max(lofar_map)) if np.max(lofar_map) > 0 else 1.0

    fig, ax = plt.subplots(figsize=(10, 5), dpi=dpi)

    mesh = ax.pcolormesh(
        freqs,
        tempos,
        lofar_map,
        shading="auto",
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(titulo)
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("Tempo (s)")

    if f_max is not None:
        ax.set_xlim(0, f_max)

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Intensidade AE-LOFAR (TPSW + log10)")

    plt.tight_layout()

    if caminho_salvar is not None:
        saida_fig = Path(caminho_salvar)
        saida_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saida_fig, dpi=dpi, bbox_inches="tight")
        print(f"AElofargrama salvo em: {saida_fig}")

    if mostrar:
        plt.show()
    else:
        plt.close(fig)


def plot_ae_hgrama(
    h_map: np.ndarray,
    tempos: np.ndarray,
    titulo: str = "AE_hgrama",
    normalizar_zscore_visual: bool = True,
    caminho_salvar: str | Path | None = None,
    dpi: int = 150,
    mostrar: bool = False,
):
    """
    Plota o mapa do espaço latente h (32 dimensões lineares do AE Puro) ao longo do tempo:
    - normalizar_zscore_visual=True: Z-score por dimensão (igual ao CMVN do MFCCgrama).
    - normalizar_zscore_visual=False: valores brutos com recorte nos percentis 2% e 98%.
    """
    n_dims = h_map.shape[1]
    dims = np.arange(n_dims)

    if normalizar_zscore_visual:
        media = np.mean(h_map, axis=0, keepdims=True)
        desvio = np.std(h_map, axis=0, keepdims=True) + 1e-8
        dados_plot = (h_map - media) / desvio
        label_cbar = "Espaço Latente AE_h Normalizado (Z-score por dim.)"
    else:
        dados_plot = h_map
        label_cbar = "Ativação do Espaço Latente AE_h (Linear)"

    vmin = float(np.percentile(dados_plot, 2.0))
    vmax = float(np.percentile(dados_plot, 98.0))
    if vmax <= vmin:
        vmax = vmin + 1.0

    fig, ax = plt.subplots(figsize=(10, 5), dpi=dpi)

    mesh = ax.pcolormesh(
        dims,
        tempos,
        dados_plot,
        shading="auto",
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(titulo)
    ax.set_xlabel(f"Dimensão Latente h (0 a {n_dims - 1})")
    ax.set_ylabel("Tempo (s)")

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(label_cbar)

    plt.tight_layout()

    if caminho_salvar is not None:
        saida_fig = Path(caminho_salvar)
        saida_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saida_fig, dpi=dpi, bbox_inches="tight")
        print(f"AE_hgrama salvo em: {saida_fig}")

    if mostrar:
        plt.show()
    else:
        plt.close(fig)


# ==============================================================================
# 3. EXECUÇÃO EM LOTE PARA TODAS AS CLASSES (A até D)
# ==============================================================================
if __name__ == "__main__":
    # --- CONFIGURAÇÕES ---
    DATABASE_DIR = Path(
        r"C:\Users\Bem-Vindo\Desktop\Acustica\Doutorado\Disciplinas"
        r"\Aprendizado_Profundo_Natanael\Trabalho_ML\Database"
    )
    DIR_AE_LOFAR_IN = DATABASE_DIR / "AE_LOFAR"
    DIR_AE_H_IN = DATABASE_DIR / "AE_h"

    DIR_AE_LOFARGRAMA_OUT = DATABASE_DIR / "AE_LOFARGRAMA"
    DIR_AE_HGRAMA_OUT = DATABASE_DIR / "AE_hgrama"

    CLASSES = ["A", "B", "C", "D"]
    FORMATO = ".png"            # ex.: ".png", ".jpg", ".pdf"
    DPI = 150
    MOSTRAR_GRAFICOS = False

    # Controle das etapas
    GERAR_AE_LOFARGRAMA = True
    GERAR_AE_HGRAMA = True     # Mude para True se quiser gerar também os AE_hgramas

    # Parâmetros originais do LOFAR (para reconstruir os eixos de frequência e tempo)
    FS_ORIGINAL = 48000.0
    DEC_RATE = 3
    N_PTS_FFT = 1024
    N_OVERLAP = 0

    NORMALIZAR_ZSCORE_H = True
    # ---------------------

    # ------------------------------------------------------------------
    # PARTE 1: AElofargrama (Database\AE_LOFAR -> Database\AE_LOFARGRAMA)
    # ------------------------------------------------------------------
    if GERAR_AE_LOFARGRAMA:
        print("================ GERANDO AElofargramas ================")
        if not DIR_AE_LOFAR_IN.exists():
            raise FileNotFoundError(f"Pasta não encontrada: {DIR_AE_LOFAR_IN}")

        for classe in CLASSES:
            pasta_in = DIR_AE_LOFAR_IN / classe
            if not pasta_in.exists():
                print(f"[Aviso] Subpasta não encontrada, pulando: {pasta_in}")
                continue

            arquivos_csv = sorted(pasta_in.glob("*.csv"), key=chave_ordenacao_numerica)
            print(f"\n--- Classe {classe} (AE_LOFAR): {len(arquivos_csv)} arquivos ---")

            pasta_out_2k = DIR_AE_LOFARGRAMA_OUT / classe / "2k"
            pasta_out_completo = DIR_AE_LOFARGRAMA_OUT / classe / "completo"
            pasta_out_2k.mkdir(parents=True, exist_ok=True)
            pasta_out_completo.mkdir(parents=True, exist_ok=True)

            for csv_path in arquivos_csv:
                lofar_map, _ = carregar_matriz_csv(csv_path, n_esperado=512)
                freqs, tempos, fs_eff = reconstruir_eixos_lofar(
                    n_janelas=lofar_map.shape[0],
                    n_bins=lofar_map.shape[1],
                    fs_original=FS_ORIGINAL,
                    dec_rate=DEC_RATE,
                    n_pts_fft=N_PTS_FFT,
                    n_overlap=N_OVERLAP,
                )

                # 1) Até 2 kHz
                fig_2k = pasta_out_2k / f"AElofargrama_{csv_path.stem} até 2kHz{FORMATO}"
                plot_ae_lofargrama(
                    lofar_map=lofar_map,
                    freqs=freqs,
                    tempos=tempos,
                    titulo=f"{csv_path.stem} até 2kHz (Fs = {int(fs_eff)} Hz)",
                    f_max=2000,
                    caminho_salvar=fig_2k,
                    dpi=DPI,
                    mostrar=MOSTRAR_GRAFICOS,
                )

                # 2) Completo (até 8 kHz)
                fig_comp = pasta_out_completo / f"AElofargrama_{csv_path.stem} completo{FORMATO}"
                plot_ae_lofargrama(
                    lofar_map=lofar_map,
                    freqs=freqs,
                    tempos=tempos,
                    titulo=f"{csv_path.stem} completo (Fs = {int(fs_eff)} Hz)",
                    f_max=None,
                    caminho_salvar=fig_comp,
                    dpi=DPI,
                    mostrar=MOSTRAR_GRAFICOS,
                )

    # ------------------------------------------------------------------
    # PARTE 2 (OPCIONAL): AE_hgrama (Database\AE_h -> Database\AE_hgrama)
    # ------------------------------------------------------------------
    if GERAR_AE_HGRAMA:
        print("\n================ GERANDO AE_hgramas ================")
        if not DIR_AE_H_IN.exists():
            raise FileNotFoundError(f"Pasta não encontrada: {DIR_AE_H_IN}")

        for classe in CLASSES:
            pasta_in = DIR_AE_H_IN / classe
            if not pasta_in.exists():
                print(f"[Aviso] Subpasta não encontrada, pulando: {pasta_in}")
                continue

            arquivos_csv = sorted(pasta_in.glob("*.csv"), key=chave_ordenacao_numerica)
            print(f"\n--- Classe {classe} (AE_h): {len(arquivos_csv)} arquivos ---")

            pasta_out_h = DIR_AE_HGRAMA_OUT / classe
            pasta_out_h.mkdir(parents=True, exist_ok=True)

            for csv_path in arquivos_csv:
                h_map, _ = carregar_matriz_csv(csv_path, n_esperado=32)
                _, tempos, fs_eff = reconstruir_eixos_lofar(
                    n_janelas=h_map.shape[0],
                    n_bins=512,
                    fs_original=FS_ORIGINAL,
                    dec_rate=DEC_RATE,
                    n_pts_fft=N_PTS_FFT,
                    n_overlap=N_OVERLAP,
                )

                fig_h = pasta_out_h / f"AE_hgrama_{csv_path.stem}{FORMATO}"
                plot_ae_hgrama(
                    h_map=h_map,
                    tempos=tempos,
                    titulo=f"{csv_path.stem} - AE_hgrama (32 dims, Fs = {int(fs_eff)} Hz)",
                    normalizar_zscore_visual=NORMALIZAR_ZSCORE_H,
                    caminho_salvar=fig_h,
                    dpi=DPI,
                    mostrar=MOSTRAR_GRAFICOS,
                )

    print("\nConcluído!")
    if GERAR_AE_LOFARGRAMA:
        print(f"- AElofargramas salvos em: {DIR_AE_LOFARGRAMA_OUT}")
    if GERAR_AE_HGRAMA:
        print(f"- AE_hgramas salvos em:    {DIR_AE_HGRAMA_OUT}")