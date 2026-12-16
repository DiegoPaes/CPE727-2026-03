"""Pacote da dissertação: dados da B3 e modelos de previsão do prêmio de risco.

Três subpacotes, cada um com uma responsabilidade:

  config                     caminhos, período, hiperparâmetros calibrados e
                             constantes da comparação geral vs. setores

  dados/      do dado bruto até X, y (não sabe que modelos existem)
    fetchers                 download dos dados brutos (B3, Yahoo, CDI)
    cleaners                 ajuste de preços por proventos/desdobramentos
    universo                 filtro de liquidez (quais ativos entram em cada mês)
    painel                   painel mensal ticker x mês com alvo e 8 features
    carregar                 atalho para ler os arquivos e montar o painel
    split                    elegíveis + divisão temporal treino/validação/teste

  modelos/    só as classes de modelo (não sabem de onde vêm os dados)
    base                     BaseRegressorModel: interface fit/predict/evaluate
    sklearn_modelos          regressão linear, SVR, MLP e Random Forest
    svr_pytorch              SVR escrito à mão em PyTorch (notebook 10)

  experimentos/  juntam dados + modelos para gerar os resultados da dissertação
    comparacao_setorial      modelo geral vs. modelos por setor
    tuning                   calibração (Optuna) de todos os modelos: RF, SVR
                             (e kernels), MLP NN1-NN5 -- um laço só
    importancia_features     importância das features (drop-column)
    backtest_carteira        carteiras long-short a partir das previsões
"""
