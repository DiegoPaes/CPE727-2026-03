# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 22:05:44 2026

@author: Lofar Analysis - https://github.com/natmourajr/SonarAnalysis/blob/master/Functions/SonarFunctions/lofar.py
"""

from pathlib import Path
from scipy.io import wavfile
from scipy.signal import decimate, convolve, spectrogram
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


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

    # Se for estéreo ou multicanal (N, canais), converte para mono para análises 1D padrão
    if dados_float.ndim > 1:
        dados_mono = np.mean(dados_float, axis=1)
    else:
        dados_mono = dados_float

    duracao_s = len(dados_mono) / fs
    print(f"Arquivo: {caminho.name}")
    print(f"Sample rate (fs): {fs} Hz")
    print(f"Shape original: {dados.shape} | Dtype original: {dados.dtype}")
    print(f"Duração aproximada: {duracao_s:.2f} s ({len(dados_mono)} amostras)")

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


def lofar(
    data,
    fs,
    n_pts_fft=1024,
    n_overlap=0,
    decimation_rate=3,
    spectrum_bins_left=None,
    **tpsw_args,
):
    if not isinstance(data, np.ndarray):
        raise NotImplementedError

    if decimation_rate > 1:
        dec_data = decimate(data, decimation_rate, 10, "fir", zero_phase=True)
        Fs = fs / decimation_rate
    else:
        dec_data = data
        Fs = fs

    freq, time, power = spectrogram(
        dec_data,
        window=("hann"),
        nperseg=n_pts_fft,
        noverlap=n_overlap,
        nfft=n_pts_fft,
        fs=Fs,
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
    """
    Exibe e/ou salva LOFARgrama com:
      - Eixo X: Frequência (Hz)
      - Eixo Y: Tempo (s)
      - Cores: intensidade normalizada (TPSW + log10)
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


def salvar_arquivo_lofar(
    lofar_map: np.ndarray,
    pasta_saida: str | Path,
    class_id: str,
    file_id: int,
):
    """
    Salva a matriz LOFAR (n_janelas, 512) de um único áudio em:
    <pasta_saida>/LOFAR_<class_id>_<file_id>.csv
    com cabeçalho feature_0..feature_511, file_id, class_id.
    """
    file_id_int = int(file_id)
    if file_id_int < 1:
        raise ValueError(f"file_id deve ser >= 1, recebido: {file_id}")

    if lofar_map.ndim != 2 or lofar_map.shape[1] != 512:
        raise ValueError(f"Esperado shape (n_janelas, 512), recebido: {lofar_map.shape}")

    colunas = [f"feature_{i}" for i in range(lofar_map.shape[1])]
    df = pd.DataFrame(lofar_map, columns=colunas)
    df["file_id"] = file_id_int
    df["class_id"] = str(class_id)

    nome_csv = f"LOFAR_{class_id}_{file_id_int}.csv"
    caminho_csv = Path(pasta_saida) / nome_csv
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(caminho_csv, index=False)
    print(f"Salvo: {caminho_csv} | Linhas: {len(df)} | Colunas: {df.shape[1]}")


# ==============================================================================
# ==============================================================================

pasta_selecionados = Path(
    r"C:\Users\Bem-Vindo\Desktop\Acustica\Doutorado\Disciplinas"
    r"\Aprendizado_Profundo_Natanael\Trabalho_ML\Database\Selecionados"
)
formato = ".png"  # ex.: ".png", ".jpg", ".pdf", ".svg"
dec_rate = 3
mostrar_graficos = False  # mude para True se quiser exibir cada janela na tela

if not pasta_selecionados.exists():
    raise FileNotFoundError(f"Pasta Selecionados não encontrada: {pasta_selecionados}")

# Lista todas as subpastas de classes dentro de Selecionados (ex.: A-Tanker, B-Tug, ...)
pastas_classes = sorted(
    [p for p in pasta_selecionados.iterdir() if p.is_dir() and p.name.lower() != "lofargrama"],
    key=lambda p: p.name.lower(),
)
print(f"Encontradas {len(pastas_classes)} pastas de classes em '{pasta_selecionados}': {[p.name for p in pastas_classes]}")

pasta_database = pasta_selecionados.parent
pasta_lofar_base = pasta_database / "LOFAR"
pasta_lofar_base.mkdir(parents=True, exist_ok=True)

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

    # Cria as pastas de lofargramas dentro da pasta da classe
    pasta_lofargrama = pasta_classe / "Lofargrama"
    pasta_2k = pasta_lofargrama / "2k"
    pasta_completo = pasta_lofargrama / "completo"

    pasta_lofargrama.mkdir(parents=True, exist_ok=True)
    pasta_2k.mkdir(parents=True, exist_ok=True)
    pasta_completo.mkdir(parents=True, exist_ok=True)

    # Garante a subpasta da classe em ...\Database\LOFAR\<class_id>
    pasta_saida_classe = pasta_lofar_base / class_id
    pasta_saida_classe.mkdir(parents=True, exist_ok=True)

    for file_id, arquivo_wav in enumerate(arquivos_wav, start=1):
        name = arquivo_wav.name
        fs, audio = carregar_wav(str(arquivo_wav))

        lofar_map, freqs, tempos = lofar(
            audio,
            fs=fs,
            n_pts_fft=1024,
            n_overlap=0,
            decimation_rate=dec_rate,
        )

        # 1) Lofargrama até 2 kHz
        fig_2k = pasta_2k / f"lofargrama_{arquivo_wav.stem} até 2kHz{formato}"
        plot_lofargrama(
            lofar_map,
            freqs,
            tempos,
            titulo=f"{name} até 2kHz (Fs = {fs // dec_rate} Hz)",
            f_max=2000,
            caminho_salvar=fig_2k,
            mostrar=mostrar_graficos,
        )

        # 2) Lofargrama completo
        fig_completo = pasta_completo / f"lofargrama_{arquivo_wav.stem} completo{formato}"
        plot_lofargrama(
            lofar_map,
            freqs,
            tempos,
            titulo=f"{name} completo (Fs = {fs // dec_rate} Hz)",
            f_max=None,
            caminho_salvar=fig_completo,
            mostrar=mostrar_graficos,
        )

        # 3) CSV LOFAR_<class_id>_<file_id>.csv
        salvar_arquivo_lofar(
            lofar_map=lofar_map,
            pasta_saida=pasta_saida_classe,
            class_id=class_id,
            file_id=file_id,
        )