# Código — Previsão do retorno em excesso de ações da B3 com aprendizado de máquina

Código do artigo *Previsão do retorno em excesso de ações da B3 com aprendizado de máquina* (Pedro Ivo, PEE/COPPE/UFRJ).

## 1. Descrição

O código prevê o retorno em excesso (retorno simples do mês ou do pregão seguinte menos o CDI) das ações líquidas da B3 com 16 características de preço, volume e câmbio. Compara sete modelos — regressão linear, MLP, SVR (RBF aproximado por *random Fourier features*), árvore suave, floresta de árvores suaves, LSTM e BiLSTM — em **janela expansiva**, mensal e diária, e avalia o poder preditivo (R² fora da amostra, RMSE, *rank* IC) e uma carteira simulada dos 10% de maior retorno previsto. Há também a versão **setorial** (um modelo por setor) para comparar com o modelo geral. Os modelos são implementados em PyTorch (e scikit-learn para a regressão linear).

## 2. Organização dos arquivos

```
codigo/
├── Dockerfile, requirements.txt, pyproject.toml
├── src/tese/            configuração (config.py), leitura de dados, painel mensal, split temporal
├── data/                features.py (as 16 características), dataset.py, fetcher.py
│   ├── processed/       yahoo_dataset.parquet (preços do Yahoo Finance), setores_universo.csv
│   └── raw/             cdi_*.parquet (CDI) e dolar_*.parquet (PTAX), pequenos
├── models/              modelos (baseline_models/, modelos_interessantes/)
├── training/
│   ├── janela_expansiva.py     janela expansiva, modelo geral (mensal e diário)
│   ├── setorial_expansiva.py   janela expansiva, um modelo por setor
│   ├── previsoes.py            treino único, todos os modelos
│   ├── carteira.py             carteira simulada e erro por modelo
│   ├── avaliacao.py            métricas e gráficos de avaliação
│   └── torch_trainer.py        laço de treino (Adam, parada antecipada)
├── scripts/             figuras do artigo (histograma, curvas de perda, real x estimado)
├── tests/               testes automáticos (pytest)
└── resultados/          tabelas e previsões já geradas (os resultados do artigo)
```

## 3. Dados

Só o necessário para rodar está incluído: o painel de preços diários do Yahoo Finance (`data/processed/yahoo_dataset.parquet`, 24 MB, até 30/11/2026), os setores, o CDI e o PTAX. Com eles o código reproduz as tabelas e figuras sem baixar nada.

Não estão no repositório, por serem grandes (cerca de 5 GB), os arquivos anuais `COTAHIST` da B3, que só servem para refazer a etapa de coleta (filtro de liquidez e cobertura). Para recriá-los: `src/tese/dados/fetchers.py` (COTAHIST em <https://www.b3.com.br/pt_br/market-data-e-indices/servicos-de-dados/market-data/historico/mercado-a-vista/cotacoes-historicas/>) e `data/fetcher.py` (Yahoo Finance via `yfinance`). Os preços do Yahoo Finance podem mudar de uma coleta para outra, então uma nova coleta não garante os mesmos números do artigo.

## 4. Construção da imagem Docker

Na pasta `codigo/`:

```bash
docker build -t cpe727-pedroconceicao .
```

A imagem usa Python 3.14 e PyTorch só para CPU, com as versões fixadas em `requirements.txt`. O comando padrão da imagem roda os testes (`pytest`).

## 5. Execução

Todos os comandos gravam em `resultados/`. Monte essa pasta para guardar a saída fora do contêiner (no PowerShell, troque `$(pwd)` por `${PWD}`):

```bash
# testes
docker run --rm cpe727-pedroconceicao

# regressão linear, mensal, janela expansiva (rápido)
docker run --rm -v $(pwd)/resultados:/app/resultados cpe727-pedroconceicao \
    python -m training.janela_expansiva linear

# todos os modelos mensais, janela expansiva (MLP e SVR calibram com Optuna a cada mês; demora)
docker run --rm -v $(pwd)/resultados:/app/resultados cpe727-pedroconceicao \
    python -m training.janela_expansiva

# um modelo diário (reestima a cada pregão; demora)
docker run --rm -v $(pwd)/resultados:/app/resultados cpe727-pedroconceicao \
    python -m training.janela_expansiva linear_diario

# versão setorial, comparação com o modelo geral
docker run --rm -v $(pwd)/resultados:/app/resultados cpe727-pedroconceicao \
    python -m training.setorial_expansiva

# carteira simulada e erro por modelo (usa resultados/previsoes_janela_expansiva.parquet)
docker run --rm -v $(pwd)/resultados:/app/resultados cpe727-pedroconceicao \
    python -m training.carteira
```

As opções de cada programa estão no cabeçalho do arquivo (por exemplo, `--tentativas` no Optuna). Os nomes aceitos por `training.janela_expansiva` são `linear`, `mlp`, `svr`, `arvore`, `floresta`, `lstm`, `bilstm` (mensais) e os mesmos com sufixo `_diario`.

Figuras (gravadas em `apresentacoes/selecao_universo_liquidez2_beamer/img/`, dentro do contêiner; monte a pasta para recuperá-las):

```bash
python scripts/figura_histograma_alvo.py      # histograma do retorno em excesso e Jarque–Bera
python -m scripts.figuras_avaliacao           # real x estimado, por modelo
python scripts/figura_curvas_aprendizado.py   # curvas de perda por época (1–2 min)
```

## 6. Requisitos de hardware

- **CPU apenas**; nenhum modelo exige GPU.
- Memória: o painel diário com janelas de 20 pregões é o maior objeto; o consumo exato não foi medido.
- Tempo: a regressão linear e os testes são rápidos. Os modelos com busca de hiperparâmetros (MLP, SVR) e os diários, que reestimam a cada pregão, levam horas.

## 7. Resultados esperados

Os resultados do artigo estão em `resultados/`, para conferência:

- `comparacao_treino_unico_x_expansiva.csv`, `janela_expansiva_<modelo>[_diario].csv`: métricas por modelo;
- `previsoes_janela_expansiva.parquet`: previsão de cada observação do teste;
- `erro_por_modelo.csv`, `carteira_simulada.csv`: erro por data e carteira simulada;
- `setorial_expansiva.csv` e `setorial_expansiva/`: modelo geral versus setorial.

No teste (7 meses e 165 pregões), nenhum modelo supera a previsão zero no horizonte mensal (R² fora da amostra de −0,102 a −0,008), e no diário o melhor é +0,0001. Os valores exatos dependem da semente (42) e das versões das bibliotecas; a reprodução em outra máquina ou dentro do Docker não foi comparada número a número com estes arquivos.
