"""
Benchmark de inferência das cinco topologias (CNN, LeNet-5, ResNet50, ViT-16, ViT-32).

Por que existe: a medição embutida nos scripts de treino mede só a passada direta, em fp32, SEM aquecimento e
com cudnn.benchmark ativo. O primeiro lote paga o autoajuste do cuDNN, o que infla os modelos convolucionais
(ResNet50 e CNN). Aqui o tempo é medido depois do aquecimento, com os mesmos modelos e a mesma entrada.

O que mede: apenas a passada direta na GPU, com entrada sintética já residente na GPU. Não inclui carregamento
de imagens nem pré-processamento. O tempo de inferência não depende dos valores dos pesos, então os modelos são
criados com pesos aleatórios (nenhum download, nenhum arquivo de treino necessário).

Cuidados de método:
  - aquecimento por configuração (autoajuste do cuDNN e alocação de memória fora da medição)
  - rodadas INTERCALADAS entre os modelos (cada rodada mede todos os modelos), para que a variação de clock e de
    temperatura da GPU se espalhe igualmente entre eles
  - mediana das rodadas, com mínimo e máximo
  - conferência da contagem de parâmetros contra a dos resumos de treino (garante que a arquitetura é a mesma)

Uso (GPU livre, sem treino em paralelo):  python benchmark_inferencia.py
Saída: tela e benchmark_inferencia.txt no diretório atual.
"""
import argparse
import datetime
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
import timm

# ============================================
# CONFIGURAÇÃO
# ============================================
IMAGE_SIZE = 224
NUM_CLASSES = 2
ORDEM = ['CNN', 'LeNet-5', 'ResNet50', 'ViT-16', 'ViT-32']
NOMES_TIMM = {'ResNet50': 'resnet50', 'ViT-16': 'vit_base_patch16_224',
              'ViT-32': 'vit_base_patch32_224'}
# contagens registradas nos *_resumo.txt dos treinos
PARAMETROS_ESPERADOS = {'CNN': 23_907_650, 'LeNet-5': 5_406_606, 'ResNet50': 23_512_130, 'ViT-16': 85_800_194,
                        'ViT-32': 87_456_770}
# tempo de inferência (ms/img, fp32, lote 128, sem aquecimento) registrado nos mesmos resumos
MEDIDO_ANTES = {'CNN': 0.771, 'ResNet50': 7.674, 'ViT-16': 8.432, 'ViT-32': 3.924}  # LeNet-5: sem medição anterior
LOTE_PADRAO = 128      # mesmo lote da avaliação nos scripts de treino
LOTE_LATENCIA = 1      # latência de uma imagem por vez
CONFIGS = [('fp32', LOTE_PADRAO), ('fp16', LOTE_PADRAO), ('fp32', LOTE_LATENCIA), ('fp16', LOTE_LATENCIA)]


# ============================================
# CNN (cópia exata da definição do modelo_cnn.py)
# ============================================
def _dim_apos_bloco_conv(tamanho):
    tamanho = tamanho - 3 + 1  # convolução 3x3 sem padding, igual ao 'valid' do Keras
    return tamanho // 2  # max pooling 2x2, stride 2


class CNNCustom(nn.Module):
    """Mesma CNN do script de treino (dois blocos conv + densa), sem pesos pré-treinados, em 224x224."""
    def __init__(self, num_classes=NUM_CLASSES, tamanho_entrada=IMAGE_SIZE):
        super().__init__()
        self.bloco1 = nn.Sequential(nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25))
        self.bloco2 = nn.Sequential(nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25))
        dim_final = _dim_apos_bloco_conv(_dim_apos_bloco_conv(tamanho_entrada))
        self.oculta = nn.Linear(64 * dim_final * dim_final, 128)
        self.dropout_denso = nn.Dropout(0.45)
        self.saida = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.bloco1(x)
        x = self.bloco2(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.oculta(x))
        x = self.dropout_denso(x)
        return self.saida(x)


def _dim_apos_bloco_lenet(tamanho):
    tamanho = tamanho - 5 + 1  # convolução 5x5 sem padding
    return tamanho // 2  # average pooling 2x2


class LeNet5(nn.Module):
    """Mesma LeNet-5 do modelo_cnn.py (RGB 224x224, tanh, pooling médio), sem pesos pré-treinados."""
    def __init__(self, num_classes=NUM_CLASSES, tamanho_entrada=IMAGE_SIZE):
        super().__init__()
        self.bloco1 = nn.Sequential(nn.Conv2d(3, 6, 5), nn.Tanh(), nn.AvgPool2d(2))
        self.bloco2 = nn.Sequential(nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2))
        dim_final = _dim_apos_bloco_lenet(_dim_apos_bloco_lenet(tamanho_entrada))
        self.oculta1 = nn.Linear(16 * dim_final * dim_final, 120)
        self.oculta2 = nn.Linear(120, 84)
        self.saida = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.bloco1(x)
        x = self.bloco2(x)
        x = torch.flatten(x, 1)
        x = torch.tanh(self.oculta1(x))
        x = torch.tanh(self.oculta2(x))
        return self.saida(x)


def criar_modelo(nome):
    if nome == 'CNN':
        return CNNCustom()
    if nome == 'LeNet-5':
        return LeNet5()
    return timm.create_model(NOMES_TIMM[nome], pretrained=False, num_classes=NUM_CLASSES)


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


# ============================================
# MEDIÇÃO
# ============================================
def medir_bloco(modelo, x, n_iter, fp16):
    """ms por imagem em n_iter passadas diretas do lote x (GPU sincronizada antes e depois)."""
    torch.cuda.synchronize()
    inicio = time.perf_counter()
    with torch.inference_mode():
        if fp16:
            with torch.autocast('cuda', dtype=torch.float16):
                for _ in range(n_iter):
                    modelo(x)
        else:
            for _ in range(n_iter):
                modelo(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - inicio) / (n_iter * x.shape[0]) * 1000


def executar_benchmark(modelos, configs, medir, rodadas, iteracoes_por_lote):
    """Rodadas intercaladas: em cada rodada mede todos os modelos em todas as configurações.
    `medir(nome, precisao, lote, n_iter)` devolve ms/img."""
    resultados = {(nome, prec, lote): [] for nome in modelos for prec, lote in configs}
    for r in range(rodadas):
        for nome in modelos:
            for prec, lote in configs:
                resultados[(nome, prec, lote)].append(medir(nome, prec, lote, iteracoes_por_lote[lote]))
        print(f"   rodada {r + 1}/{rodadas} concluída", flush=True)
    return resultados


def gpu_em_uso():
    """(utilização %, memória usada MiB) da GPU 0 via nvidia-smi, ou None se indisponível."""
    try:
        saida = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        util, mem = [float(v) for v in saida.split(',')]
        return util, mem
    except Exception:
        return None


# ============================================
# RELATÓRIO
# ============================================
def montar_relatorio(cabecalho, parametros, resultados, configs, modelos):
    med = {k: float(np.median(v)) for k, v in resultados.items()}
    mn = {k: float(np.min(v)) for k, v in resultados.items()}
    mx = {k: float(np.max(v)) for k, v in resultados.items()}
    nome_cfg = {c: f"{c[0]} lote {c[1]}" for c in configs}
    linhas = list(cabecalho) + [""]

    linhas.append("Contagem de parâmetros (confere com os resumos de treino):")
    for nome in modelos:
        esperado = PARAMETROS_ESPERADOS.get(nome)
        situacao = "confere" if esperado == parametros[nome] else f"DIFERENTE (esperado {esperado:,})"
        linhas.append(f"  {nome:<10} {parametros[nome]:>12,}  {situacao}")

    linhas += ["", "Tempo de inferência, MEDIANA das rodadas (ms por imagem):"]
    cab_base = f"{'Modelo':<10}" + "".join(f"{nome_cfg[(p, l)]:>16}" for p, l in configs)
    linhas.append(cab_base + f"{'antes (fp32 128)':>20}")
    for nome in modelos:
        linha = f"{nome:<10}" + "".join(f"{med[(nome, p, l)]:>16.3f}" for p, l in configs)
        linha += f"{MEDIDO_ANTES.get(nome, float('nan')):>20.3f}"
        linhas.append(linha)

    linhas += ["", "Vazão com lote 128 (imagens por segundo, mediana):"]
    linhas.append(f"{'Modelo':<10}" + "".join(f"{nome_cfg[(p, l)]:>16}" for p, l in configs if l == LOTE_PADRAO))
    for nome in modelos:
        linhas.append(f"{nome:<10}" + "".join(f"{1000 / med[(nome, p, l)]:>16.0f}" for p, l in configs if l == LOTE_PADRAO))

    linhas += ["", "Variação entre rodadas [mínimo; máximo] (ms por imagem):"]
    larg = 22  # larga o bastante para "[18.893; 19.587]" com espaço entre colunas
    linhas.append(f"{'Modelo':<10}" + "".join(f"{nome_cfg[(p, l)]:>{larg}}" for p, l in configs))
    for nome in modelos:
        faixas = [f"[{mn[(nome, p, l)]:.3f}; {mx[(nome, p, l)]:.3f}]" for p, l in configs]
        linhas.append(f"{nome:<10}" + "".join(f"{faixa:>{larg}}" for faixa in faixas))
    return "\n".join(linhas)


# ============================================
# PRINCIPAL
# ============================================
def main():
    parser = argparse.ArgumentParser(description="Benchmark de inferência das cinco topologias")
    parser.add_argument('--rodadas', type=int, default=7, help="rodadas intercaladas por configuração")
    parser.add_argument('--iter-lote128', type=int, default=10, help="passadas por bloco com lote 128")
    parser.add_argument('--iter-lote1', type=int, default=200, help="passadas por bloco com lote 1")
    parser.add_argument('--aquecimento', type=int, default=20, help="passadas de aquecimento por configuração")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Este benchmark mede a GPU: execute em uma máquina com CUDA disponível.")
    dispositivo = torch.device('cuda')
    torch.backends.cudnn.benchmark = True  # mesmas condições dos scripts de treino

    uso = gpu_em_uso()
    aviso = ""
    if uso is not None and (uso[0] > 10 or uso[1] > 1000):
        aviso = f"ATENÇÃO: a GPU já estava em uso ({uso[0]:.0f}% de utilização, {uso[1]:.0f} MiB). Resultados podem estar distorcidos."
        print("\n" + aviso + "\n")

    print("Criando modelos (pesos aleatórios; o tempo não depende dos pesos)...")
    modelos, parametros = {}, {}
    for nome in ORDEM:
        modelos[nome] = criar_modelo(nome).to(dispositivo).eval()
        parametros[nome] = contar_parametros(modelos[nome])

    entradas = {lote: torch.randn(lote, 3, IMAGE_SIZE, IMAGE_SIZE, device=dispositivo) for lote in (LOTE_PADRAO, LOTE_LATENCIA)}
    iteracoes = {LOTE_PADRAO: args.iter_lote128, LOTE_LATENCIA: args.iter_lote1}

    def medir(nome, precisao, lote, n_iter):
        return medir_bloco(modelos[nome], entradas[lote], n_iter, fp16=(precisao == 'fp16'))

    print(f"Aquecimento ({args.aquecimento} passadas por modelo e configuração)...")
    for nome in ORDEM:
        for precisao, lote in CONFIGS:
            medir(nome, precisao, lote, args.aquecimento)

    print("Medindo...")
    resultados = executar_benchmark(ORDEM, CONFIGS, medir, args.rodadas, iteracoes)

    cabecalho = [
        "BENCHMARK DE INFERÊNCIA (passada direta na GPU, entrada sintética, sem carregamento de imagens)",
        f"Data: {datetime.datetime.now():%Y-%m-%d %H:%M}",
        f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}",
        f"timm {timm.__version__} | cudnn.benchmark=True | pesos aleatórios",
        f"Aquecimento: {args.aquecimento} passadas | rodadas intercaladas: {args.rodadas} | passadas por bloco: "
        f"lote {LOTE_PADRAO} = {args.iter_lote128}, lote {LOTE_LATENCIA} = {args.iter_lote1}",
        "fp16 = torch.autocast (mesma precisão mista usada no treino); fp32 = precisão simples (medição anterior)"]
    if uso is not None:
        cabecalho.append(f"GPU antes do teste: {uso[0]:.0f}% de utilização, {uso[1]:.0f} MiB em uso")
    if aviso:
        cabecalho.append(aviso)

    relatorio = montar_relatorio(cabecalho, parametros, resultados, CONFIGS, ORDEM)
    print("\n" + relatorio)
    with open('benchmark_inferencia.txt', 'w', encoding='utf-8') as f:
        f.write(relatorio)
    print("\nSalvo em benchmark_inferencia.txt")


if __name__ == "__main__":
    main()
