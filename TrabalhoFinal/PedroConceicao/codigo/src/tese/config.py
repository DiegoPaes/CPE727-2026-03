"""Configuração central do projeto: caminhos de pastas, período da amostra e
hiperparâmetros já calibrados.

Tudo que é "número mágico" ou caminho de arquivo usado em mais de um lugar
fica aqui, pra existir UMA fonte só. Se precisar mudar o período da amostra
ou a pasta dos dados, mude aqui -- notebooks e scripts leem deste arquivo.

Os caminhos são calculados a partir da localização deste arquivo, não da
pasta de onde o código é rodado. Por isso funcionam igual dentro de um
notebook em notebooks/, de um script em scripts/ ou do terminal na raiz.
"""

from pathlib import Path

# --- pastas ---------------------------------------------------------------
# config.py está em <raiz>/src/tese/, então a raiz fica 2 níveis acima.
RAIZ = Path(__file__).resolve().parents[2]

PASTA_DADOS = RAIZ / "data"
PASTA_RAW = PASTA_DADOS / "raw"                  # downloads brutos (COTAHIST, CDI, eventos)
PASTA_PROCESSED = PASTA_DADOS / "processed"      # dados já tratados
PASTA_YAHOO_CACHE = PASTA_DADOS / "yahoo_dataset"  # 1 parquet por ticker (cache do Yahoo)
PASTA_RESULTADOS = RAIZ / "resultados"           # tabelas e figuras da dissertação (vai pro git)

# --- arquivos principais ---------------------------------------------------
ARQUIVO_COTAHIST_PROCESSADO = PASTA_PROCESSED / "prices_daily.parquet"
ARQUIVO_PRECOS_YAHOO = PASTA_PROCESSED / "yahoo_dataset.parquet"
ARQUIVO_SETORES = PASTA_PROCESSED / "setores_universo.csv"
ARQUIVO_FUNDAMENTALISTAS = PASTA_PROCESSED / "fundamentalistas_universo.csv"

# --- período ---------------------------------------------------------------
# Fixar o FIM é o que torna o projeto replicável: sem ele, baixar os dados de
# novo daqui a um mês traria mais meses, as datas de corte treino/validação/
# teste mudariam e todos os resultados mudariam junto.
ANOS_COTAHIST = range(2010, 2027)   # arquivos anuais da B3 (2010 a 2026)
INICIO_DOWNLOAD = "2016-01-01"      # início do download (Yahoo e CDI)
FIM_AMOSTRA = "2026-11-30"          # último dia de dado usado na dissertação
INICIO_AMOSTRA = "2019-06-01"       # início do painel (antes disso há anomalias de cobertura)

ARQUIVO_CDI = PASTA_RAW / f"cdi_{INICIO_DOWNLOAD}_{FIM_AMOSTRA}.parquet"

# --- erros de preço conhecidos ----------------------------------------------
# Retornos diários do Yahoo que são erro de ajuste de preço (conferidos em 12/2026
# contra a B3, quando havia dado). Vale para o que é calculado do dado DIÁRIO nas
# sequências e nas features extras; o retorno mensal do painel não muda.
# (ticker, primeiro dia, último dia; None = até o fim)
RETORNOS_INVALIDOS = [
    ("AZUL3", "2026-02-06", None),          # preço salta para R$ 30 milhões; sem dado na B3
    ("NATU3", "2019-09-16", "2019-09-16"),  # Yahoo -48%, B3 +3%
    ("PCAR3", "2021-03-01", "2021-03-01"),  # Yahoo +112%, B3 -72% (data ex)
    ("UGPA3", "2021-06-28", "2021-06-28"),  # Yahoo +119%, B3 +1%
]

# --- ativos fora da análise, por enquanto ----------------------------------
# RAIZ4 e RAIZ55 são a mesma série no Yahoo, com um retorno falso de ~+3.500%
# em 03/11/2026. Os dados continuam no parquet; para reincluir, esvazie a lista.
TICKERS_EXCLUIDOS = ["RAIZ4", "RAIZ55"]

# --- reprodutibilidade -------------------------------------------------------
RANDOM_STATE = 42

# --- hiperparâmetros calibrados (grupo GERAL) --------------------------------
# Saída da calibração com Optuna dos notebooks 05 (SVR) e 06 (MLP), linha
# "GERAL (todos os setores)". Usados nos notebooks 07 (importância das
# features) e 08 (carteiras long-short). Se recalibrar, atualize só aqui.
SVR_GERAL_CALIBRADO = dict(
    kernel="rbf",
    C=0.67564627752669,
    epsilon=0.001985138106392917,
    gamma=0.006173652259215254,
)

MLP_GERAL_CALIBRADO = dict(
    hidden_layer_sizes=(32, 16),  # NN2, a arquitetura vencedora no grupo geral
    activation="relu",
    solver="sgd",
    max_iter=2000,
    random_state=RANDOM_STATE,
    alpha=0.23242497154235917,
    learning_rate_init=0.04418159,
    learning_rate="invscaling",
    momentum=0.77517265,
)

# --- comparação geral vs. setores -------------------------------------------
# Tamanho mínimo de treino pra confiar num modelo setorial. Setores com
# menos que isso não treinam modelo próprio (mas ainda entram na comparação
# via o modelo geral) -- ver aviso impresso em experimentos/comparacao_setorial.py quando isso acontece.
MIN_OBS_TREINO_SETOR = 20

# Rótulo da linha do grupo geral. Usado na comparação setorial e nos
# tunings -- centralizado aqui pra as três tabelas (linear, SVR, MLP)
# poderem ser filtradas/concatenadas pelo mesmo nome.
ROTULO_GERAL = "GERAL (todos os setores)"
