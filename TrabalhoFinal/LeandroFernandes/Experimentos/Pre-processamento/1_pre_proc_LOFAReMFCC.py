# -*- coding: utf-8 -*-
"""
Pipeline completo de pré-processamento em lote (LOFAR + MFCC)
para classes em Database/Selecionados.
@author: Lofar Analysis - https://github.com/natmourajr/SonarAnalysis/blob/master/Functions/SonarFunctions/lofar.py
"""

from pathlib import Path
from scipy.io import wavfile
from scipy.signal import decimate, convolve, spectrogram
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import librosa


def carregar_wav(caminho_audio: str):
    caminho = Path(caminho_audio)
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    fs, dados = wavfile.read(caminho)

    # Converte inteiros (ex.: int16, int32) para float64 normalizado [-1.0, 1.0]
    if np.issubdtype(dados.dtype, np.integer):
        dados_float = dados.astype(np.float64) / np.iinfo(dados.dtype).max
    else:
        dados_float = dados.astype(np.float64)

    # Se for estéreo ou multicanal (N, canais), converte para mono
    if dados_float.ndim > 1:
        dados_mono = np.mean(dados_float, axis=1)
    else:
        dados_mono = dados_float

    duracao_s = len(dados_mono) / fs
    print(f"Arquivo: {caminho.name} | Fs: {fs} Hz | Duração: {duracao_s:.2f} s ({len(dados_mono)} amostras)")
    return fs, dados_mono


def tpsw(x, npts=None, n=None, p=None, a=None):
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if npts is None:
        npts = x.shape[0]
    if n is None:
        n = int(round(npts * 0.04 / 2.0 + 1))
    if p is None:
        p = int(round(n / 8.0 + 1))
    if a is None:
        a = 2.0
    if p > 0:
        h = np.concatenate((np.ones((n - p + 1)), np.zeros(2 * p - 1), np.ones((n - p + 1))), axis=None)
    else:
        h = np.ones((1, 2 * n + 1))
        p = 1
    h /= np.linalg.norm(h, 1)

    def apply_on_spectre(xs):
        return convolve(h, xs, mode="full")

    mx = np.apply_along_axis(apply_on_spectre, arr=x, axis=0)
    ix = int(np.floor((h.shape[0] + 1) / 2.0))  # Defasagem do filtro
    mx = mx[ix - 1 : npts + ix - 1]  # Corrige da defasagem
    # Corrige os pontos extremos do espectro
    ixp = ix - p
    mult = 2 * ixp / np.concatenate([np.ones(p - 1) * ixp, range(ixp, 2 * ixp + 1)], axis=0)[:, np.newaxis]
    mx[:ix, :] = mx[:ix, :] * (np.matmul(mult, np.ones((1, x.shape[1]))))
    mx[npts - ix : npts, :] = mx[npts - ix : npts, :] * np.matmul(np.flipud(mult), np.ones((1, x.shape[1])))
    # Elimina picos para a segunda etapa da filtragem
    indl = (x - a * mx) > 0
    x = np.where(indl, mx, x)
    mx = np.apply_along_axis(apply_on_spectre, arr=x, axis=0)
    mx = mx[ix - 1 : npts + ix - 1, :]
    # Corrige pontos extremos do espectro
    mx[:ix, :] = mx[:ix, :] * (np.matmul(mult, np.ones((1, x.shape[1]))))
    mx[npts - ix : npts, :] = mx[npts - ix : npts, :] * np.matmul(np.flipud(mult), np.ones((1, x.shape[1])))
    return mx


def decimar_sinal(data: np.ndarray, fs: int, decimation_rate: int = 3):
    if not isinstance(data, np.ndarray):
        raise NotImplementedError
    if decimation_rate > 1:
        dec_data = decimate(data, decimation_rate, 10, "fir", zero_phase=True)
        fs_eff = fs / decimation_rate
    else:
        dec_data = data
        fs_eff = float(fs)
    return dec_data, fs_eff


def lofar_de_sinal_decimado(
    dec_data: np.ndarray,
    fs_eff: float,
    n_pts_fft: int = 1024,
    n_overlap: int = 0,
    spectrum_bins_left: int | None = None,
    **tpsw_args,
):
    freq, time, power = spectrogram(
        dec_data,
        window=("hann"),
        nperseg=n_pts_fft,
        noverlap=n_overlap,
        nfft=n_pts_fft,
        fs=fs_eff,
        detrend=False,
        axis=0,
        scaling="spectrum",
        mode="magnitude",
    )
    power = np.absolute(power)
    power = power / tpsw(power, **tpsw_args)
    power = np.log10(power)
    power[power < -0.2] = 0

    if spectrum_bins_left is None:
        spectrum_bins_left = power.shape[0]
    power = power[1 : spectrum_bins_left + 1]
    freq = freq[1 : spectrum_bins_left + 1]

    return np.transpose(power), freq, time


def extrair_mfcc(
    dec_data: np.ndarray,
    fs_eff: float,
    n_mfcc: int = 32,
    n_fft: int = 1024,
    hop_length: int = 1024,
):
    """
    Extrai MFCC alinhado às janelas de n_fft amostras sem sobreposição (hop_length=n_fft).
    Retorna matriz (n_janelas, n_mfcc) e vetor de tempos (n_janelas,).
    """
    n_janelas = (len(dec_data) - n_fft) // hop_length + 1 if len(dec_data) >= n_fft else 0
    if n_janelas <= 0:
        raise ValueError("Sinal menor que n_fft após decimação.")

    sinal_cortado = dec_data[: (n_janelas - 1) * hop_length + n_fft].astype(np.float64)

    mfcc_raw = librosa.feature.mfcc(
        y=sinal_cortado,
        sr=fs_eff,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        center=False,
    )
    mfcc_map = np.transpose(mfcc_raw)  # (n_janelas, n_mfcc)
    tempos_mfcc = np.arange(mfcc_map.shape[0]) * (hop_length / fs_eff)
    return mfcc_map, tempos_mfcc


def plot_lofargrama(
    lofar_map: np.ndarray,
    freqs: np.ndarray,
    tempos: np.ndarray,
    titulo: str = "LOFARgrama",
    f_max: float | None = None,
    percentil_vmax: float = 99.5,
    caminho_salvar: str | Path | None = None,
    dpi: int = 150,
    mostrar: bool = False,
):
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
    cbar.set_label("Intensidade LOFAR (TPSW + log10)")

    plt.tight_layout()

    if caminho_salvar is not None:
        saida_fig = Path(caminho_salvar)
        saida_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saida_fig, dpi=dpi, bbox_inches="tight")
        print(f"Figura salva em: {saida_fig}")

    if mostrar:
        plt.show()
    else:
        plt.close(fig)


def plot_mfccgrama(
    mfcc_map: np.ndarray,
    tempos: np.ndarray,
    titulo: str = "MFCCgrama",
    ignorar_c0: bool = True,
    normalizar_cmvn_visual: bool = True,
    caminho_salvar: str | Path | None = None,
    dpi: int = 150,
    mostrar: bool = False,
):
    """
    Visualização padrão em acústica submarina para MFCCgrama:
      - Remove c0 (energia global) apenas na visualização para não saturar a escala.
      - Normaliza por coeficiente (CMVN) apenas na visualização.
      - Eixo X: Coeficiente MFCC | Eixo Y: Tempo (s) | Colormap: 'jet'.
    """
    if ignorar_c0 and mfcc_map.shape[1] > 1:
        dados_plot = mfcc_map[:, 1:]
        coefs = np.arange(1, mfcc_map.shape[1])
    else:
        dados_plot = mfcc_map
        coefs = np.arange(mfcc_map.shape[1])

    if normalizar_cmvn_visual:
        media = np.mean(dados_plot, axis=0, keepdims=True)
        desvio = np.std(dados_plot, axis=0, keepdims=True) + 1e-8
        dados_plot = (dados_plot - media) / desvio
        label_cbar = "MFCC Normalizado (Z-score por coef.)"
        vmin = float(np.percentile(dados_plot, 2.0))
        vmax = float(np.percentile(dados_plot, 98.0))
    else:
        label_cbar = "Amplitude MFCC"
        vmin = float(np.percentile(dados_plot, 1.0))
        vmax = float(np.percentile(dados_plot, 99.0))

    if vmax <= vmin:
        vmax = vmin + 1.0

    fig, ax = plt.subplots(figsize=(10, 5), dpi=dpi)

    mesh = ax.pcolormesh(
        coefs,
        tempos,
        dados_plot,
        shading="auto",
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(titulo)
    ax.set_xlabel("Coeficiente MFCC" + (" (c1 a c31)" if ignorar_c0 else " (c0 a c31)"))
    ax.set_ylabel("Tempo (s)")

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(label_cbar)

    plt.tight_layout()

    if caminho_salvar is not None:
        saida_fig = Path(caminho_salvar)
        saida_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saida_fig, dpi=dpi, bbox_inches="tight")
        print(f"MFCCgrama salvo em: {saida_fig}")

    if mostrar:
        plt.show()
    else:
        plt.close(fig)


def salvar_arquivo_features(
    features: np.ndarray,
    pasta_saida: str | Path,
    prefixo: str,
    class_id: str,
    file_id: int,
):
    """
    Salva matriz (n_janelas, n_features) em:
    <pasta_saida>/<prefixo>_<class_id>_<file_id>.csv
    com cabeçalho feature_0..feature_{k-1}, file_id, class_id.
    """
    file_id_int = int(file_id)
    if file_id_int < 1:
        raise ValueError(f"file_id deve ser >= 1, recebido: {file_id}")

    if features.ndim != 2:
        raise ValueError(f"Esperado array 2D, recebido shape: {features.shape}")

    colunas = [f"feature_{i}" for i in range(features.shape[1])]
    df = pd.DataFrame(features, columns=colunas)
    df["file_id"] = file_id_int
    df["class_id"] = str(class_id)

    nome_csv = f"{prefixo}_{class_id}_{file_id_int}.csv"
    caminho_csv = Path(pasta_saida) / nome_csv
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(caminho_csv, index=False)
    print(f"Salvo: {caminho_csv} | Linhas: {len(df)} | Colunas: {df.shape[1]}")


# ==============================================================================
# EXECUÇÃO COMPLETA EM LOTE (LOFAR + MFCC) PARA Database\Selecionados
# ==============================================================================

pasta_selecionados = Path(
    r"C:\Users\Bem-Vindo\Desktop\Acustica\Doutorado\Disciplinas"
    r"\Aprendizado_Profundo_Natanael\Trabalho_ML\Database\Selecionados"
)
formato = ".png"  # ex.: ".png", ".jpg", ".pdf", ".svg"
dec_rate = 3
n_pts_fft = 1024
n_overlap = 0
n_mfcc = 32
mostrar_graficos = False  # deixe False para rodar todas as classes sem pausas

if not pasta_selecionados.exists():
    raise FileNotFoundError(f"Pasta Selecionados não encontrada: {pasta_selecionados}")

pastas_classes = sorted(
    [p for p in pasta_selecionados.iterdir() if p.is_dir()],
    key=lambda p: p.name.lower(),
)
print(
    f"Encontradas {len(pastas_classes)} pastas de classes em '{pasta_selecionados}': "
    f"{[p.name for p in pastas_classes]}"
)

pasta_database = pasta_selecionados.parent
pasta_lofar_base = pasta_database / "LOFAR"
pasta_mfcc_base = pasta_database / "MFCC"
pasta_lofar_base.mkdir(parents=True, exist_ok=True)
pasta_mfcc_base.mkdir(parents=True, exist_ok=True)

for pasta_classe in pastas_classes:
    ultima_pasta = pasta_classe.name
    if not ultima_pasta:
        continue

    class_id = ultima_pasta[0].upper()

    # Lê apenas os arquivos .wav diretamente na pasta da classe (sem subpastas)
    arquivos_wav = sorted(
        [p for p in pasta_classe.glob("*.wav") if p.is_file()],
        key=lambda p: p.name.lower(),
    )
    print(f"\n--- Classe '{class_id}' ({ultima_pasta}): {len(arquivos_wav)} arquivos .wav ---")

    # Pastas de gráficos dentro da pasta da classe
    pasta_lofargrama = pasta_classe / "Lofargrama"
    pasta_2k = pasta_lofargrama / "2k"
    pasta_completo = pasta_lofargrama / "completo"
    pasta_mfccgrama = pasta_classe / "MFCCgrama"

    pasta_lofargrama.mkdir(parents=True, exist_ok=True)
    pasta_2k.mkdir(parents=True, exist_ok=True)
    pasta_completo.mkdir(parents=True, exist_ok=True)
    pasta_mfccgrama.mkdir(parents=True, exist_ok=True)

    # Pastas de CSVs em Database/LOFAR/<class_id> e Database/MFCC/<class_id>
    pasta_saida_lofar = pasta_lofar_base / class_id
    pasta_saida_mfcc = pasta_mfcc_base / class_id
    pasta_saida_lofar.mkdir(parents=True, exist_ok=True)
    pasta_saida_mfcc.mkdir(parents=True, exist_ok=True)

    for file_id, arquivo_wav in enumerate(arquivos_wav, start=1):
        name = arquivo_wav.name
        fs, audio = carregar_wav(str(arquivo_wav))

        # Decimação compartilhada (ex.: 48000 Hz -> 16000 Hz)
        dec_data, fs_eff = decimar_sinal(audio, fs=fs, decimation_rate=dec_rate)

        # 1) LOFAR (512 bins positivos sem DC)
        lofar_map, freqs, tempos_lofar = lofar_de_sinal_decimado(
            dec_data=dec_data,
            fs_eff=fs_eff,
            n_pts_fft=n_pts_fft,
            n_overlap=n_overlap,
        )

        fig_2k = pasta_2k / f"lofargrama_{arquivo_wav.stem} até 2kHz{formato}"
        plot_lofargrama(
            lofar_map,
            freqs,
            tempos_lofar,
            titulo=f"{name} até 2kHz (Fs = {int(fs_eff)} Hz)",
            f_max=2000,
            caminho_salvar=fig_2k,
            mostrar=mostrar_graficos,
        )

        fig_completo = pasta_completo / f"lofargrama_{arquivo_wav.stem} completo{formato}"
        plot_lofargrama(
            lofar_map,
            freqs,
            tempos_lofar,
            titulo=f"{name} completo (Fs = {int(fs_eff)} Hz)",
            f_max=None,
            caminho_salvar=fig_completo,
            mostrar=mostrar_graficos,
        )

        salvar_arquivo_features(
            features=lofar_map,
            pasta_saida=pasta_saida_lofar,
            prefixo="LOFAR",
            class_id=class_id,
            file_id=file_id,
        )

        # 2) MFCC (32 coeficientes alinhados às janelas de 1024 amostras)
        mfcc_map, tempos_mfcc = extrair_mfcc(
            dec_data=dec_data,
            fs_eff=fs_eff,
            n_mfcc=n_mfcc,
            n_fft=n_pts_fft,
            hop_length=n_pts_fft - n_overlap,
        )

        fig_mfcc = pasta_mfccgrama / f"mfccgrama_{arquivo_wav.stem}{formato}"
        plot_mfccgrama(
            mfcc_map=mfcc_map,
            tempos=tempos_mfcc,
            titulo=f"{name} - MFCCgrama ({n_mfcc} coef, Fs = {int(fs_eff)} Hz)",
            ignorar_c0=True,
            normalizar_cmvn_visual=True,
            caminho_salvar=fig_mfcc,
            mostrar=mostrar_graficos,
        )

        salvar_arquivo_features(
            features=mfcc_map,
            pasta_saida=pasta_saida_mfcc,
            prefixo="MFCC",
            class_id=class_id,
            file_id=file_id,
        )