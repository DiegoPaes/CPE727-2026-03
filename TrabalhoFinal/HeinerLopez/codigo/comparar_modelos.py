"""Comparação isolada entre modelos: lê os *_resultados.json de DIRETORIO_RESULTADOS e gera estatísticas e figuras comparativas, sem torch nem re-treino."""
import os
import json
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score, matthews_corrcoef,
                              confusion_matrix, roc_curve, precision_recall_curve)
from scipy.stats import friedmanchisquare, norm, t as t_student
try:
    from scipy.stats import studentized_range  # diferença crítica do Nemenyi (Demšar, 2006)
except ImportError:
    studentized_range = None
try:
    from scikit_posthocs import posthoc_nemenyi_friedman  # usado no post-hoc da Seção 4.2 do documento
except ImportError:
    posthoc_nemenyi_friedman = None  # se não estiver instalado, seguimos sem o diagrama de diferença crítica
try:
    from statsmodels.stats.contingency_tables import mcnemar  # usado na comparação par a par da Seção 4.3
except ImportError:
    mcnemar = None
import matplotlib
matplotlib.use("module://mplcairo.base")
import matplotlib.pyplot as plt

# ============================================
# CONFIGURAÇÕES — mesmos caminhos usados pelos scripts de treino
# ============================================
DIRETORIO_GRAFICA = "/home/hlopez/ufrj/_codigo_deep_learning_comparison/_graficas"
DIRETORIO_RESULTADOS = "/home/hlopez/ufrj/_codigo_deep_learning_comparison/_resultados"
N_BOOTSTRAP = 10000  # número de reamostragens para o intervalo de confiança do teste (Seção 4.4)
SEMENTE_BOOTSTRAP = 42  # semente fixa: o mesmo arquivo de resultados sempre gera os mesmos intervalos
CLASSES = ['BEN', 'MAL']  # ordem alfabética do ImageFolder: 0=BEN, 1=MAL
BASELINE = 'LeNet-5'  # modelo de referência da comparação (nome como em *_resultados.json)
os.makedirs(os.path.join(DIRETORIO_GRAFICA, "comparativos"), exist_ok=True)


def print_mensagem(mensagem):
    print("-"*50)  # separador visual usado em todo o log de execução
    print(mensagem)
    print("-"*50)


# ============================================
# MÉTRICAS (necessário para o bootstrap de reamostragem)
# ============================================
class Metricas:
    """Reúne o conjunto de métricas robustas ao desbalanceio exigidas pela metodologia."""
    @staticmethod
    def calcular(y_true, y_pred, y_prob):
        y_true, y_pred, y_prob = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # taxa de acerto na classe BEN
        tem_as_duas_classes = len(set(y_true)) > 1  # AUC não existe se só há uma classe presente no lote
        return {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
            'precision_mal': float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
            'recall_mal': float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
            'specificity_ben': float(especificidade),
            'f1_mal': float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
            'auc_roc': float(roc_auc_score(y_true, y_prob)) if tem_as_duas_classes else float('nan'),
            'auc_pr': float(average_precision_score(y_true, y_prob)) if tem_as_duas_classes else float('nan'),
            'mcc': float(matthews_corrcoef(y_true, y_pred))
        }


def _bootstrap_f1(y_true, y_prob, n_reamostras, semente, limiar=0.5, bloco=1000):
    """F1 (MAL) em n_reamostras reamostragens com reposição do teste, vetorizado; a semente fixa dá as mesmas reamostragens a todos os modelos."""
    y_true = np.asarray(y_true).astype(bool)
    predito = np.asarray(y_prob) >= limiar
    n = len(y_true)
    rng = np.random.default_rng(semente)
    f1 = np.empty(n_reamostras)
    for i0 in range(0, n_reamostras, bloco):
        b = min(bloco, n_reamostras - i0)
        idx = rng.integers(0, n, size=(b, n))
        yt, yp = y_true[idx], predito[idx]
        tp = np.sum(yt & yp, axis=1)
        fp = np.sum(~yt & yp, axis=1)
        fn = np.sum(yt & ~yp, axis=1)
        denominador = 2 * tp + fp + fn
        f1[i0:i0 + b] = np.where(denominador > 0, 2 * tp / np.maximum(denominador, 1), 0.0)
    return f1


# ============================================
# CARREGAMENTO DOS RESULTADOS JÁ SALVOS
# ============================================
def carregar_todos_resultados(resultados_dir):
    modelos = {}
    for arquivo in os.listdir(resultados_dir):
        if arquivo.endswith('_resultados.json'):
            with open(os.path.join(resultados_dir, arquivo)) as f:
                r = json.load(f)
                modelos[r['nome']] = r
    return modelos


# ============================================
# ANÁLISES ESTATÍSTICAS (Seções 4 e 5.3 do documento)
# ============================================
def relatorio_variancia(modelos, resultados_dir):
    linhas = ["ANÁLISE DE VARIÂNCIA ENTRE FOLDS (experimento E2, Seção 5.3)",
              "Desvio-padrão amostral (n-1) e IC95% pela distribuição t de Student com n-1 graus de liberdade.",
              "As dobras compartilham dados de treino, então o IC é aproximado.", ""]
    for nome, r in modelos.items():
        valores = np.array([[f[k] for k in ['f1_mal', 'recall_mal', 'auc_pr', 'mcc']] for f in r['cv']['E2']])
        n = len(valores)
        media = valores.mean(axis=0)
        desvio = valores.std(axis=0, ddof=1) if n > 1 else np.full(valores.shape[1], np.nan)
        ic = t_student.ppf(0.975, n - 1) * desvio / np.sqrt(n) if n > 1 else np.full(valores.shape[1], np.nan)
        linhas.append(f"{nome}: F1={media[0]:.4f}±{desvio[0]:.4f} (IC95% ±{ic[0]:.4f}) | "
                      f"Recall={media[1]:.4f}±{desvio[1]:.4f} (IC95% ±{ic[1]:.4f}) | "
                      f"AUC-PR={media[2]:.4f}±{desvio[2]:.4f} (IC95% ±{ic[2]:.4f}) | "
                      f"MCC={media[3]:.4f}±{desvio[3]:.4f} (IC95% ±{ic[3]:.4f})")
    with open(os.path.join(resultados_dir, 'analise_variancia.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(linhas))


def _postos_medios(matriz, nomes):
    """Posto médio de cada modelo nas dobras (1 = melhor F1; empates recebem a média), como no diagrama de Demšar (2006)."""
    return pd.DataFrame(matriz, columns=nomes).rank(axis=1, ascending=False).mean()


def _diferenca_critica(k, n, alfa=0.05):
    """Diferença crítica de Nemenyi: CD = q_alfa * sqrt(k(k+1)/(6n)), com q_alfa da amplitude studentizada (df infinito) / raiz de 2."""
    if studentized_range is None:
        return None
    try:
        q = studentized_range.isf(alfa, k, 1e6) / np.sqrt(2)  # df muito grande ≈ infinito
        return float(q * np.sqrt(k * (k + 1) / (6 * n)))
    except Exception:
        return None


def friedman_nemenyi(modelos, resultados_dir, grafica_dir, metrica='f1_mal'):
    nomes = list(modelos.keys())
    matriz = np.array([[f[metrica] for f in modelos[n]['cv']['E2']] for n in nomes]).T  # folds x modelos
    stat, p = friedmanchisquare(*matriz.T)
    linhas = [f"TESTE DE FRIEDMAN (métrica: {metrica}, experimento E2, Seção 4.1)", f"Estatística={stat:.4f}  p-valor={p:.6f}", ""]
    n_dobras, k_modelos = matriz.shape
    postos = _postos_medios(matriz, nomes).sort_values()
    linhas.append("Postos médios nas dobras (1 = melhor F1; menor posto = melhor; empates recebem a média):")
    linhas += [f"  {nome:<12}{posto:.2f}" for nome, posto in postos.items()]
    cd = _diferenca_critica(k_modelos, n_dobras)
    if cd is not None:
        linhas.append(f"Diferença crítica de Nemenyi (alfa = 0.05, k = {k_modelos}, n = {n_dobras}): {cd:.2f} postos")
    linhas.append("")
    if p < 0.05 and posthoc_nemenyi_friedman is not None:
        nemenyi = posthoc_nemenyi_friedman(matriz)
        nemenyi.index, nemenyi.columns = nomes, nomes
        linhas.append("Diferença significativa entre modelos — post-hoc de Nemenyi (Seção 4.2):")
        linhas.append(nemenyi.to_string())
        plot_diferenca_critica(nomes, matriz, grafica_dir)
    elif p < 0.05:
        linhas.append("Significativo, mas scikit-posthocs não está instalado (pip install scikit-posthocs)")
    else:
        linhas.append("Sem diferença estatisticamente significativa entre os modelos (p ≥ 0.05)")
    with open(os.path.join(resultados_dir, 'friedman_nemenyi.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(linhas))


def _fmt_p(p):
    return "<1e-06" if p < 1e-6 else f"{p:.6f}"


def _holm(p_valores):
    """Correção de Holm (step-down, 1979) para comparações múltiplas: controla o FWER e é mais poderosa que Bonferroni."""
    m = len(p_valores)
    ordem = np.argsort(p_valores)
    ajustados = np.empty(m)
    maximo = 0.0
    for posicao, i in enumerate(ordem):
        maximo = max(maximo, min(1.0, (m - posicao) * p_valores[i]))
        ajustados[i] = maximo
    return ajustados


def mcnemar_bootstrap(modelos, resultados_dir, alfa=0.05):
    nomes = list(modelos.keys())
    linhas_bootstrap = ["INTERVALOS DE CONFIANÇA POR BOOTSTRAP (teste, experimento E2, Seção 4.4)",
                        f"Percentis 2.5 e 97.5 de {N_BOOTSTRAP} reamostragens com reposição do conjunto de teste; semente {SEMENTE_BOOTSTRAP}; limiar 0.5.",
                        "Todos os modelos usam as mesmas reamostragens.", ""]
    y_true = np.array(modelos[nomes[0]]['teste']['E2']['y_true'])  # mesma ordem de imagens para todos os modelos

    pares = []  # (nome_a, nome_b, estatística, p-valor, A certo e B errado, A errado e B certo)
    if mcnemar is not None:
        for nome_a, nome_b in itertools.combinations(nomes, 2):
            pred_a = np.array(modelos[nome_a]['teste']['E2']['y_pred'])
            pred_b = np.array(modelos[nome_b]['teste']['E2']['y_pred'])
            acerto_a, acerto_b = pred_a == y_true, pred_b == y_true
            tabela = np.array([[np.sum(acerto_a & acerto_b), np.sum(acerto_a & ~acerto_b)],
                               [np.sum(~acerto_a & acerto_b), np.sum(~acerto_a & ~acerto_b)]])
            resultado = mcnemar(tabela, exact=True)
            pares.append((nome_a, nome_b, resultado.statistic, resultado.pvalue, int(tabela[0][1]), int(tabela[1][0])))

    linhas_mcnemar = ["McNEMAR ENTRE PARES DE MODELOS (teste, experimento E2, Seção 4.3)", ""]
    if mcnemar is None:
        linhas_mcnemar.append("statsmodels não está instalado (pip install statsmodels)")
    elif pares:
        p_holm = _holm([par[3] for par in pares])
        linhas_mcnemar += [
            "Teste exato (binomial); estatística = min(b, c).",
            "b = A certo e B errado; c = A errado e B certo (A e B são o primeiro e o segundo modelo do par).",
            f"Correção de Holm para {len(pares)} comparações (alfa = {alfa}).", "",
            f"{'Par':<26}{'estat.':>8}{'b':>6}{'c':>6}{'p-valor':>12}{'p-Holm':>12}  Signif. (Holm)"]
        for (nome_a, nome_b, estatistica, p_bruto, b_cnt, c_cnt), p_ajustado in zip(pares, p_holm):
            linhas_mcnemar.append(f"{nome_a + ' vs ' + nome_b:<26}{estatistica:>8.0f}{b_cnt:>6d}{c_cnt:>6d}"
                                  f"{_fmt_p(p_bruto):>12}{_fmt_p(p_ajustado):>12}  {'sim' if p_ajustado < alfa else 'não'}")

    for nome in nomes:
        y_prob = np.array(modelos[nome]['teste']['E2']['y_prob'])
        amostras = _bootstrap_f1(y_true, y_prob, N_BOOTSTRAP, SEMENTE_BOOTSTRAP)
        baixo, alto = np.percentile(amostras, [2.5, 97.5])
        linhas_bootstrap.append(f"{nome}: F1 (MAL) IC95% bootstrap = [{baixo:.4f}, {alto:.4f}]")
    with open(os.path.join(resultados_dir, 'mcnemar.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(linhas_mcnemar))
    with open(os.path.join(resultados_dir, 'bootstrap_ic.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(linhas_bootstrap))


def comparacao_baseline(modelos, resultados_dir, baseline=BASELINE, alfa=0.05):
    """Compara cada modelo com a linha de base: diferenças no teste, McNemar com Holm, post-hoc de Friedman contra controle e diferenças por dobra."""
    if baseline not in modelos:
        print(f"   ⚠️ Linha de base '{baseline}' não encontrada; comparação com a linha de base ignorada")
        return
    outros = [n for n in _ordenar_modelos(modelos) if n != baseline]  # ordem das tabelas do artigo
    if not outros:
        return
    y_true = np.array(modelos[baseline]['teste']['E2']['y_true'])
    linhas = [f"COMPARAÇÃO COM A LINHA DE BASE: {baseline} (experimento E2)",
              f"Δ = modelo − {baseline}. Teste: limiar 0.5. Todas as comparações usam os mesmos dados do teste e as mesmas dobras.", ""]

    linhas += ["1. DIFERENÇAS NO TESTE (Δ de cada métrica; IC95% bootstrap pareado do ΔF1, "
               f"{N_BOOTSTRAP} reamostragens, semente {SEMENTE_BOOTSTRAP})", "",
               f"{'Modelo':<12}{'ΔF1':>9}{'ΔAUC-ROC':>10}{'ΔAUC-PR':>9}{'ΔMCC':>8}{'ΔBal.acc':>10}  IC95% ΔF1 (bootstrap)"]
    base_m = modelos[baseline]['teste']['E2']['metrics']
    f1_base = _bootstrap_f1(y_true, np.array(modelos[baseline]['teste']['E2']['y_prob']), N_BOOTSTRAP, SEMENTE_BOOTSTRAP)
    for nome in outros:
        m = modelos[nome]['teste']['E2']['metrics']
        f1_modelo = _bootstrap_f1(y_true, np.array(modelos[nome]['teste']['E2']['y_prob']), N_BOOTSTRAP, SEMENTE_BOOTSTRAP)
        baixo, alto = np.percentile(f1_modelo - f1_base, [2.5, 97.5])  # mesmas reamostragens: diferença pareada
        linhas.append(f"{nome:<12}{m['f1_mal'] - base_m['f1_mal']:>+9.4f}{m['auc_roc'] - base_m['auc_roc']:>+10.4f}"
                      f"{m['auc_pr'] - base_m['auc_pr']:>+9.4f}{m['mcc'] - base_m['mcc']:>+8.4f}"
                      f"{m['balanced_accuracy'] - base_m['balanced_accuracy']:>+10.4f}  [{baixo:+.4f}, {alto:+.4f}]")

    linhas += ["", f"2. McNEMAR CONTRA {baseline} (teste exato; Holm para {len(outros)} comparações, alfa = {alfa})",
               f"b = modelo certo e {baseline} errado; c = modelo errado e {baseline} certo.", ""]
    if mcnemar is None:
        linhas.append("statsmodels não está instalado (pip install statsmodels)")
    else:
        pred_base = np.array(modelos[baseline]['teste']['E2']['y_pred']) == y_true
        brutos, contagens = [], []
        for nome in outros:
            acerto = np.array(modelos[nome]['teste']['E2']['y_pred']) == y_true
            tabela = np.array([[np.sum(acerto & pred_base), np.sum(acerto & ~pred_base)],
                               [np.sum(~acerto & pred_base), np.sum(~acerto & ~pred_base)]])
            brutos.append(mcnemar(tabela, exact=True).pvalue)
            contagens.append((int(tabela[0][1]), int(tabela[1][0])))
        ajustados = _holm(brutos)
        linhas.append(f"{'Modelo':<12}{'b':>6}{'c':>6}{'p-valor':>12}{'p-Holm':>12}  Signif. (Holm)")
        for nome, (b, c), p_bruto, p_aj in zip(outros, contagens, brutos, ajustados):
            linhas.append(f"{nome:<12}{b:>6d}{c:>6d}{_fmt_p(p_bruto):>12}{_fmt_p(p_aj):>12}  {'sim' if p_aj < alfa else 'não'}")

    nomes = list(modelos.keys())
    matriz = np.array([[f['f1_mal'] for f in modelos[n]['cv']['E2']] for n in nomes]).T  # dobras x modelos
    n_dobras, k = matriz.shape
    linhas += ["", f"3. POST-HOC DE FRIEDMAN CONTRA O CONTROLE {baseline} (F1 por dobra; Holm para {len(outros)} comparações)", ""]
    if k < 3:
        linhas.append("Friedman exige ao menos 3 modelos.")
    else:
        postos = _postos_medios(matriz, nomes)
        erro = np.sqrt(k * (k + 1) / (6 * n_dobras))
        cd = float(norm.ppf(1 - alfa / (2 * (k - 1))) * erro)  # diferença crítica de Bonferroni-Dunn (Demšar, 2006)
        z = {n: (postos[n] - postos[baseline]) / erro for n in outros}
        brutos = [float(2 * norm.sf(abs(z[n]))) for n in outros]
        ajustados = _holm(brutos)
        linhas += [f"Diferença crítica de Bonferroni-Dunn (alfa = {alfa}, k = {k}, n = {n_dobras}): {cd:.2f} postos",
                   f"Posto médio de {baseline}: {postos[baseline]:.2f} (menor posto = melhor)", "",
                   f"{'Modelo':<12}{'posto':>7}{'dif. postos':>13}{'z':>8}{'p-valor':>12}{'p-Holm':>12}  Signif. (Holm)"]
        for nome, p_bruto, p_aj in zip(outros, brutos, ajustados):
            linhas.append(f"{nome:<12}{postos[nome]:>7.2f}{postos[baseline] - postos[nome]:>+13.2f}{z[nome]:>8.2f}"
                          f"{_fmt_p(p_bruto):>12}{_fmt_p(p_aj):>12}  {'sim' if p_aj < alfa else 'não'}")

    linhas += ["", f"4. DIFERENÇA DE F1 POR DOBRA CONTRA {baseline} (média ± desvio n-1; IC95% t de Student; dobras compartilham dados, IC aproximado)", ""]
    f1_base_cv = np.array([f['f1_mal'] for f in modelos[baseline]['cv']['E2']])
    for nome in outros:
        delta = np.array([f['f1_mal'] for f in modelos[nome]['cv']['E2']]) - f1_base_cv
        n = len(delta)
        desvio = delta.std(ddof=1)
        ic = t_student.ppf(0.975, n - 1) * desvio / np.sqrt(n)
        linhas.append(f"{nome:<12}ΔF1 = {delta.mean():+.4f} ± {desvio:.4f} (IC95% ±{ic:.4f})  |  melhor que {baseline} em {int(np.sum(delta > 0))}/{n} dobras")
    with open(os.path.join(resultados_dir, 'comparacao_baseline.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(linhas))


# ============================================
# FORMATAÇÃO DAS FIGURAS (nomes de exibição e vírgula decimal)
# ============================================
DECIMAL_VIRGULA = True  # figuras em português: vírgula como separador decimal (False volta ao ponto)
NOMES_EXIBICAO = {'cnn': 'CNN'}  # os arquivos de resultados usam 'cnn'; nas figuras aparece 'CNN'
METRICAS_EXIBICAO = {'f1_mal': 'F1 (MAL)', 'recall_mal': 'Recall (MAL)', 'precision_mal': 'Precisão (MAL)', 'mcc': 'MCC',
                     'auc_pr': 'AUC-PR', 'auc_roc': 'AUC-ROC', 'balanced_accuracy': 'Acurácia balanceada',
                     'accuracy': 'Acurácia', 'specificity_ben': 'Especificidade (BEN)'}


ORDEM_MODELOS = ['cnn', 'LeNet-5', 'ResNet50', 'ViT-16', 'ViT-32']  # mesma ordem das tabelas do artigo
CORES_MODELOS = {'ViT-16': '#1f77b4', 'ResNet50': '#ff7f0e', 'cnn': '#2ca02c', 'ViT-32': '#d62728', 'LeNet-5': '#9467bd'}
_CORES_EXTRAS = ['#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']  # modelos fora da lista acima, em ordem de aparição
_COR_ATRIBUIDA = {}


def _ordenar_modelos(modelos):
    """Modelos na ordem das tabelas (ORDEM_MODELOS), os desconhecidos ao final; vale só para as figuras."""
    conhecidos = [n for n in ORDEM_MODELOS if n in modelos]
    extras = [n for n in modelos if n not in ORDEM_MODELOS]
    return {n: modelos[n] for n in conhecidos + extras}


def _cor(nome):
    """Cor fixa por modelo, igual em todas as figuras e independente da ordem de plotagem."""
    if nome in CORES_MODELOS:
        return CORES_MODELOS[nome]
    if nome not in _COR_ATRIBUIDA:
        _COR_ATRIBUIDA[nome] = _CORES_EXTRAS[len(_COR_ATRIBUIDA) % len(_CORES_EXTRAS)]
    return _COR_ATRIBUIDA[nome]


def _nome(nome):
    return NOMES_EXIBICAO.get(nome, nome)


def _metrica(chave):
    return METRICAS_EXIBICAO.get(chave, chave)


def _num(valor, casas=3):
    texto = f"{valor:.{casas}f}"
    return texto.replace('.', ',') if DECIMAL_VIRGULA else texto


def _pct(valor, casas=2):
    texto = f"{valor:.{casas}%}"
    return texto.replace('.', ',') if DECIMAL_VIRGULA else texto


def _rotulos_ticks(ax, eixo='ambos'):
    """Reescreve os rótulos numéricos dos eixos com vírgula decimal e casas decimais uniformes."""
    if not DECIMAL_VIRGULA:
        return
    for nome_eixo in ('x', 'y'):
        if eixo not in ('ambos', nome_eixo):
            continue
        if nome_eixo == 'x':
            obter, definir_t, definir_r, lim = ax.get_xticks, ax.set_xticks, ax.set_xticklabels, ax.get_xlim()
            definir_lim = ax.set_xlim
        else:
            obter, definir_t, definir_r, lim = ax.get_yticks, ax.set_yticks, ax.set_yticklabels, ax.get_ylim()
            definir_lim = ax.set_ylim
        ticks = [t for t in obter() if min(lim) - 1e-9 <= t <= max(lim) + 1e-9]
        casas = 0
        for t in ticks:
            texto = f"{t:.6f}".rstrip('0').rstrip('.')
            casas = max(casas, len(texto.split('.')[1]) if '.' in texto else 0)
        definir_t(ticks)
        definir_r([f"{t:.{casas}f}".replace('.', ',') for t in ticks])
        definir_lim(lim)  # preserva os limites originais


def _curva_pr_degraus(y_true, y_prob):
    """Pontos da curva Precision-Recall em degraus ('steps-pre', recall crescente a partir de (0, 1)); a área sob os degraus é a average_precision_score."""
    precisao, recall, _ = precision_recall_curve(y_true, y_prob)
    mascara = recall > 0
    return (np.concatenate([[0.0], recall[mascara][::-1]]), np.concatenate([[1.0], precisao[mascara][::-1]]))


def _salvar(fig, caminho):
    fig.savefig(caminho, dpi=600, bbox_inches='tight')
    plt.close(fig)


def _grupos_nemenyi(postos_ordenados, cd):
    """Grupos maximais de modelos cuja diferença de posto médio não excede a diferença crítica (não diferem pelo Nemenyi)."""
    n, grupos = len(postos_ordenados), []
    for i in range(n):
        j = i
        while j + 1 < n and postos_ordenados[j + 1][1] - postos_ordenados[i][1] <= cd + 1e-9:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in grupos):
            grupos.append((i, j))
    return grupos


def plot_diferenca_critica(nomes, matriz, grafica_dir):
    """Diagrama de diferença crítica (Demšar, 2006): postos médios, barra CD e barras ligando modelos que não diferem pelo Nemenyi."""
    postos = _postos_medios(matriz, nomes).sort_values(kind='stable')  # menor posto = melhor
    k, n_dobras = len(nomes), matriz.shape[0]
    cd = _diferenca_critica(k, n_dobras)
    lista = [(nome, float(posto)) for nome, posto in postos.items()]
    n_esq = (k + 1) // 2
    esquerda = lista[:n_esq]            # melhores: do melhor ao pior, rótulos à esquerda
    direita = lista[n_esq:][::-1]       # piores: do pior ao melhor, rótulos à direita
    espaco, nivel0 = 0.33, 0.72
    n_niveis = max(len(esquerda), len(direita), 1)
    fundo = -(nivel0 + espaco * (n_niveis - 1)) - 0.35

    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.set_xlim(1 - 2.0, k + 2.0)
    ax.set_ylim(fundo, 1.0)
    ax.hlines(0, 1, k, color='black', linewidth=1.2)
    for t in range(1, k + 1):
        ax.vlines(t, 0, 0.07, color='black', linewidth=1.2)
        ax.text(t, 0.11, str(t), ha='center', va='bottom', fontsize=9)
    if cd is not None:
        y_cd = 0.62
        ax.plot([1, 1 + cd], [y_cd, y_cd], color='black', linewidth=1.5)
        ax.vlines([1, 1 + cd], y_cd - 0.04, y_cd + 0.04, color='black', linewidth=1.5)
        ax.text(1 + cd / 2, y_cd + 0.07, f"CD = {_num(cd, 2)}", ha='center', va='bottom', fontsize=9)
        for g, (i, j) in enumerate(_grupos_nemenyi(lista, cd)):
            y_barra = -0.13 - 0.16 * g
            ax.plot([lista[i][1], lista[j][1]], [y_barra, y_barra], color='#2C3E50', linewidth=4.5, solid_capstyle='round')
    for j, (nome, posto) in enumerate(esquerda):
        y = -(nivel0 + espaco * j)
        ax.plot([posto, posto, 1 - 0.25], [0, y, y], color='black', linewidth=0.9)
        ax.text(1 - 0.32, y, f"{_nome(nome)} ({_num(posto, 2)})", ha='right', va='center', fontsize=9)
    for j, (nome, posto) in enumerate(direita):
        y = -(nivel0 + espaco * j)
        ax.plot([posto, posto, k + 0.25], [0, y, y], color='black', linewidth=0.9)
        ax.text(k + 0.32, y, f"{_nome(nome)} ({_num(posto, 2)})", ha='left', va='center', fontsize=9)
    for _, posto in lista:
        ax.plot(posto, 0, 'o', color='#3498DB', markersize=7, zorder=3)
    ax.axis('off')
    ax.set_title("Diagrama de diferença crítica (Friedman + Nemenyi, α = 0,05)" if DECIMAL_VIRGULA
                 else "Diagrama de diferença crítica (Friedman + Nemenyi, α = 0.05)", fontsize=11)
    nota = "Posto médio nas dobras (1 = melhor). "
    if cd is not None:
        nota += "Modelos ligados por uma barra espessa não diferem significativamente (diferença de posto ≤ CD)."
    fig.text(0.5, 0.0, nota, ha='center', va='top', fontsize=8)
    _salvar(fig, os.path.join(grafica_dir, "comparativos", "diferenca_critica.png"))


# ============================================
# GRÁFICOS COMPARATIVOS ENTRE MODELOS (Seção 6.2 e 6.3)
# ============================================
def plot_roc_sobrepostas(modelos, caminho):
    fig, ax = plt.subplots(figsize=(7, 6))
    for nome, r in modelos.items():
        y_true, y_prob = r['teste']['E2']['y_true'], r['teste']['E2']['y_prob']
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, color=_cor(nome), label=f"{_nome(nome)} (AUC = {_num(roc_auc_score(y_true, y_prob))})")
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Classificador aleatório')
    ax.set_xlabel('Taxa de falsos positivos (1 − especificidade)')
    ax.set_ylabel('Taxa de verdadeiros positivos (recall)')
    ax.set_title('Curvas ROC (teste, E2)')
    ax.legend(loc='lower right')
    _rotulos_ticks(ax)
    fig.tight_layout()
    _salvar(fig, caminho)


def plot_pr_sobrepostas(modelos, caminho):
    fig, ax = plt.subplots(figsize=(7, 6))
    for nome, r in modelos.items():
        y_true, y_prob = r['teste']['E2']['y_true'], r['teste']['E2']['y_prob']
        auc_pr = average_precision_score(y_true, y_prob)
        # curva em degraus, como a AUC-PR é calculada (a interpolação linear sugeriria pontos de operação inexistentes)
        recall_plot, precisao_plot = _curva_pr_degraus(y_true, y_prob)
        ax.plot(recall_plot, precisao_plot, drawstyle='steps-pre', color=_cor(nome), label=f"{_nome(nome)} (AUC-PR = {_num(auc_pr)})")
    ax.set_xlabel('Recall (sensibilidade)')
    ax.set_ylabel('Precisão')
    ax.set_title('Curvas Precision–Recall (teste, E2)')
    ax.legend(loc='lower left', bbox_to_anchor=(0.04, 0.02))
    _rotulos_ticks(ax)
    fig.tight_layout()
    _salvar(fig, caminho)


def plot_curvas_aprendizado_sobrepostas(modelos, caminho):
    fig, ax = plt.subplots(figsize=(8, 6))
    for nome, r in modelos.items():
        perda = r['history_final']['E2']['train_loss']
        ax.plot(np.arange(1, len(perda) + 1), perda, color=_cor(nome), label=_nome(nome))
    ax.set_xlabel('Época')
    ax.set_ylabel('Perda de treino (entropia cruzada ponderada)')
    ax.set_title('Convergência dos modelos (E2, modelo final)')
    ax.legend()
    _rotulos_ticks(ax)
    fig.tight_layout()
    _salvar(fig, caminho)


def plot_barras_e1_vs_e2(modelos, caminho):
    metricas, nomes = ['f1_mal', 'recall_mal', 'precision_mal', 'mcc'], list(modelos.keys())
    x, largura = np.arange(len(nomes)), 0.38
    dados = {m: ([modelos[n]['teste']['E1']['metrics'][m] for n in nomes],
                 [modelos[n]['teste']['E2']['metrics'][m] for n in nomes]) for m in metricas}
    ymax = 1.15 * max(max(e1 + e2) for e1, e2 in dados.values())  # mesmo eixo vertical em todos os painéis
    fig, eixos = plt.subplots(2, 2, figsize=(11, 8.2), sharey=True)
    for ax, metrica in zip(eixos.ravel(), metricas):
        e1, e2 = dados[metrica]
        barras_e1 = ax.bar(x - largura / 2, e1, largura, label='E1 (sem ponderação)', color='#95A5A6')
        barras_e2 = ax.bar(x + largura / 2, e2, largura, label='E2 (com ponderação de classe)', color='#3498DB')
        for barras in (barras_e1, barras_e2):
            for barra in barras:  # valor sobre cada barra (deixa explícito o zero da CNN em E1)
                ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 0.012 * ymax,
                        _num(barra.get_height(), 2), ha='center', va='bottom', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([_nome(n) for n in nomes])
        ax.set_title(_metrica(metrica))
        ax.set_ylim(0, ymax)
    for ax in eixos[:, 0]:
        ax.set_ylabel('Valor da métrica (teste)')
    _rotulos_ticks(eixos[0][0], 'y')  # eixo vertical compartilhado
    handles, rotulos = eixos[0][0].get_legend_handles_labels()
    fig.legend(handles, rotulos, loc='lower center', ncol=2, frameon=False)  # legenda única, fora das barras
    fig.suptitle('Efeito da ponderação de classe por arquitetura (teste)', fontweight='bold')
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    _salvar(fig, caminho)


def plot_boxplot_folds(modelos, caminho):
    nomes = list(modelos.keys())
    dados = [[f['f1_mal'] for f in modelos[n]['cv']['E2']] for n in nomes]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    # com poucas dobras os "outliers" do boxplot são artefato: não são desenhados, e os pontos de cada dobra aparecem
    ax.boxplot(dados, tick_labels=[_nome(n) for n in nomes], showfliers=False, widths=0.5,
               medianprops=dict(color='#E67E22', linewidth=1.6))  # matplotlib >= 3.9: 'tick_labels'
    rng = np.random.default_rng(0)  # deslocamento horizontal fixo, só para os pontos não se sobreporem
    for i, valores in enumerate(dados, start=1):
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(valores)), valores, s=28, color='#2C3E50', zorder=3,
                   label='Dobras individuais' if i == 1 else None)
        ax.scatter(i, float(np.mean(valores)), marker='D', s=42, color='#E74C3C', zorder=4,
                   label='Média' if i == 1 else None)
    ax.set_ylabel('F1 (MAL) por dobra')
    ax.set_title(f'Variabilidade entre dobras (E2, {len(dados[0])} dobras)')
    ax.legend(loc='lower right')
    _rotulos_ticks(ax, 'y')
    fig.tight_layout()
    _salvar(fig, caminho)


def plot_calibracao_sobreposta(modelos, caminho):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Perfeitamente calibrado')
    for nome, r in modelos.items():
        y_true, y_prob = np.array(r['teste']['E2']['y_true']), np.array(r['teste']['E2']['y_prob'])
        bins = np.linspace(0, 1, 11)
        indices = np.digitize(y_prob, bins) - 1
        frac_real = [y_true[indices == b].mean() if np.any(indices == b) else np.nan for b in range(10)]
        prob_media = [y_prob[indices == b].mean() if np.any(indices == b) else np.nan for b in range(10)]
        ax.plot(prob_media, frac_real, 'o-', color=_cor(nome), label=_nome(nome))
    ax.set_xlabel('Probabilidade prevista (MAL)')
    ax.set_ylabel('Fração real de positivos')
    ax.set_title('Calibração (teste, E2)')
    ax.legend(loc='upper left')
    _rotulos_ticks(ax)
    fig.tight_layout()
    _salvar(fig, caminho)


def plot_recall_precision_dispersao(modelos, caminho):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for nome, r in modelos.items():
        m = r['teste']['E2']['metrics']
        ax.scatter(m['recall_mal'], m['precision_mal'], s=90, color=_cor(nome))
        ax.annotate(_nome(nome), (m['recall_mal'], m['precision_mal']), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel('Recall (MAL)')
    ax.set_ylabel('Precisão (MAL)')
    ax.set_title('Compromisso entre recall e precisão (teste, E2)')
    _rotulos_ticks(ax)
    fig.tight_layout()
    _salvar(fig, caminho)


def plot_custo_vs_desempenho(modelos, caminho):
    fig, ax = plt.subplots(figsize=(7, 6))
    for nome, r in modelos.items():
        x, y = r['custo']['tempo_epoca_seg'], r['teste']['E2']['metrics']['f1_mal']
        ax.scatter(x, y, s=90, color=_cor(nome))
        ax.annotate(_nome(nome), (x, y), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel('Tempo de treino por época (s)')
    ax.set_ylabel('F1 (MAL, teste)')
    ax.set_title('Custo vs. desempenho (E2)')
    _rotulos_ticks(ax)
    fig.tight_layout()
    _salvar(fig, caminho)


def plot_matrizes_confusao_grade(modelos, caminho):
    nomes = list(modelos.keys())
    fig, eixos = plt.subplots(1, len(nomes), figsize=(4 * len(nomes), 4))
    eixos = np.atleast_1d(eixos)
    for ax, nome in zip(eixos, nomes):
        cm = confusion_matrix(modelos[nome]['teste']['E2']['y_true'], modelos[nome]['teste']['E2']['y_pred'],
                              labels=[0, 1], normalize='true')
        _plot_matriz_en_eixo(ax, cm, _nome(nome))
    fig.suptitle('Matrizes de confusão no teste (E2), lado a lado', y=1.04)
    fig.tight_layout()
    _salvar(fig, caminho)


def _matriz_confusao_desde_metricas(metrics, n_ben, n_mal):
    """Reconstrói a matriz de confusão de E1 (o JSON só tem 'metrics') com recall_mal, specificity_ben e as contagens BEN/MAL do teste (de E2)."""
    tp = metrics['recall_mal'] * n_mal
    tn = metrics['specificity_ben'] * n_ben
    fn = n_mal - tp
    fp = n_ben - tn
    cm_conteos = np.array([[tn, fp], [fn, tp]])  # filas/columnas en orden BEN=0, MAL=1
    return cm_conteos / cm_conteos.sum(axis=1, keepdims=True)


def _plot_matriz_en_eixo(ax, cm, titulo):
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, _pct(cm[i, j]), ha='center', va='center', color='black' if cm[i, j] < 0.6 else 'white')
    ax.set_xticks([0, 1]), ax.set_xticklabels(CLASSES)
    ax.set_yticks([0, 1]), ax.set_yticklabels(CLASSES)
    ax.set_xlabel('Predito')
    ax.set_ylabel('Real')
    ax.set_title(titulo)


def plot_matrizes_confusao_grade_e1(modelos, caminho):
    """Grade 1xN com as matrizes de confusão de E1 (sem ponderação), reconstruídas das métricas; mostra colapsos para a classe majoritária."""
    nomes = list(modelos.keys())
    fig, eixos = plt.subplots(1, len(nomes), figsize=(4 * len(nomes), 4))
    eixos = np.atleast_1d(eixos)
    for ax, nome in zip(eixos, nomes):
        y_true_e2 = np.array(modelos[nome]['teste']['E2']['y_true'])
        n_ben, n_mal = int((y_true_e2 == 0).sum()), int((y_true_e2 == 1).sum())
        cm = _matriz_confusao_desde_metricas(modelos[nome]['teste']['E1']['metrics'], n_ben, n_mal)
        _plot_matriz_en_eixo(ax, cm, _nome(nome))
    fig.suptitle('Matrizes de confusão no teste (E1, sem ponderação), lado a lado', y=1.04)
    fig.tight_layout()
    _salvar(fig, caminho)


def plot_matrizes_confusao_grade_e1_e2(modelos, caminho):
    """Grade 2xN: E1 (sem ponderação) na fila superior e E2 (com ponderação) na inferior, uma coluna por modelo."""
    nomes = list(modelos.keys())
    fig, eixos = plt.subplots(2, len(nomes), figsize=(4 * len(nomes), 8.4))
    eixos = np.atleast_2d(eixos)
    for col, nome in enumerate(nomes):
        y_true_e2 = np.array(modelos[nome]['teste']['E2']['y_true'])
        n_ben, n_mal = int((y_true_e2 == 0).sum()), int((y_true_e2 == 1).sum())
        cm_e1 = _matriz_confusao_desde_metricas(modelos[nome]['teste']['E1']['metrics'], n_ben, n_mal)
        _plot_matriz_en_eixo(eixos[0][col], cm_e1, _nome(nome))
        cm_e2 = confusion_matrix(modelos[nome]['teste']['E2']['y_true'], modelos[nome]['teste']['E2']['y_pred'],
                                 labels=[0, 1], normalize='true')
        _plot_matriz_en_eixo(eixos[1][col], cm_e2, _nome(nome))
    fig.suptitle('Matrizes de confusão no teste: E1 (sem ponderação) vs. E2 (com ponderação de classe)', fontweight='bold')
    fig.tight_layout(rect=[0.03, 0, 1, 0.96], h_pad=2.2)
    fig.text(0.01, 0.73, "E1", fontsize=13, fontweight='bold', rotation=90, va='center')
    fig.text(0.01, 0.28, "E2", fontsize=13, fontweight='bold', rotation=90, va='center')
    _salvar(fig, caminho)


def graficos_comparativos(modelos, grafica_dir):
    modelos = _ordenar_modelos(modelos)  # figuras na ordem das tabelas (CNN, LeNet-5, ResNet50, ViT-16, ViT-32)
    pasta = os.path.join(grafica_dir, "comparativos")
    plot_roc_sobrepostas(modelos, os.path.join(pasta, "roc_sobrepostas.png"))
    plot_pr_sobrepostas(modelos, os.path.join(pasta, "pr_sobrepostas.png"))
    plot_curvas_aprendizado_sobrepostas(modelos, os.path.join(pasta, "curvas_aprendizado_sobrepostas.png"))
    plot_barras_e1_vs_e2(modelos, os.path.join(pasta, "barras_e1_vs_e2.png"))
    plot_boxplot_folds(modelos, os.path.join(pasta, "boxplot_folds.png"))
    plot_calibracao_sobreposta(modelos, os.path.join(pasta, "calibracao.png"))
    plot_recall_precision_dispersao(modelos, os.path.join(pasta, "recall_vs_precision.png"))
    plot_custo_vs_desempenho(modelos, os.path.join(pasta, "custo_vs_desempenho.png"))
    plot_matrizes_confusao_grade(modelos, os.path.join(pasta, "matrizes_confusao_grade.png"))
    plot_matrizes_confusao_grade_e1(modelos, os.path.join(pasta, "matrizes_confusao_grade_e1.png"))
    plot_matrizes_confusao_grade_e1_e2(modelos, os.path.join(pasta, "matrizes_confusao_grade_e1_e2.png"))


# ============================================
# ORQUESTRAÇÃO — equivalente a GerenciadorValidacaoCruzada.comparar_modelos()
# ============================================
def comparar_modelos(resultados_dir=DIRETORIO_RESULTADOS, grafica_dir=DIRETORIO_GRAFICA):
    modelos = carregar_todos_resultados(resultados_dir)
    if not modelos:
        print(f"   ⚠️ Nenhum arquivo *_resultados.json encontrado em {resultados_dir}")
        return
    print(f"   📁 {len(modelos)} modelo(s) encontrado(s): {', '.join(modelos.keys())}")
    # todos os JSON devem ter o MESMO y_true (McNemar e bootstrap usam o do primeiro modelo); senão sairiam errados sem aviso
    nome_ref = next(iter(modelos))
    y_ref = np.array(modelos[nome_ref]['teste']['E2']['y_true'])
    for nome, r in modelos.items():
        if not np.array_equal(np.array(r['teste']['E2']['y_true']), y_ref):
            raise SystemExit(f"   ❌ y_true de '{nome}' difere do de '{nome_ref}': resultados gerados com testes diferentes. "
                             f"Refaça a avaliação desse modelo antes de comparar.")
    print(f"   ✅ y_true idêntico em todos os modelos (MAL={int(y_ref.sum())}/{len(y_ref)})")
    relatorio_variancia(modelos, resultados_dir)
    if len(modelos) < 2:
        print("   ℹ️ Só há um modelo salvo até agora — a comparação entre arquiteturas fica pendente")
        return
    friedman_nemenyi(modelos, resultados_dir, grafica_dir)
    mcnemar_bootstrap(modelos, resultados_dir)
    comparacao_baseline(modelos, resultados_dir)
    graficos_comparativos(modelos, grafica_dir)


def main():
    print_mensagem("📊 Recompondo comparações a partir dos resultados já salvos (sem re-treinar)")
    comparar_modelos()
    print_mensagem("✅ Comparação concluída — gráficos e relatórios atualizados em disco")


if __name__ == '__main__':
    main()