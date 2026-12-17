# Experimentos de comparação da cobertura textual

Esta pasta reúne os **resultados originais de três protocolos complementares** sobre o mesmo conjunto de notícias:

| Experimento | Entrada / processamento | Resultados |
|---|---|---|
| [NorBERTo Base 8192](norberto_base_8192/) | Até 8.192 tokens, contexto longo | Configuração, métricas e previsões originais |
| [NorBERTo Base 128](norberto_base_128/) | **Até 128 tokens, com truncamento** | **Controle de entrada curta** na comparação com NorBERTo 8192 |
| [BERTimbau hierárquico](bertimbau_hierarquico_completo/) | Documento dividido em blocos de 510 tokens de conteúdo, CLS médio | Configuração, métricas e previsões originais |

**Por que o NorBERTo 128 está em `experimentos_contexto_longo/`?** O nome identifica a **série de experimentos sobre extensão de contexto**, não o limite de entrada de cada modelo. O NorBERTo 128 **não é um modelo de contexto longo**: é a condição de comparação por truncamento.

## Relação com `analise_qualitativa/`

- **Nesta pasta:** arquivos exportados das execuções originais (parâmetros e métricas de validação/teste, além de `previsoes_teste_final.csv`).
- **Em [`analise_qualitativa/`](../../analise_qualitativa/):** previsões correspondentes preparadas para comparação **artigo a artigo**, com identificador estável, rótulo real, predição e atribuição aos cinco blocos disjuntos do mesmo teste.

Para o NorBERTo 128, consulte [os cinco blocos](../../analise_qualitativa/norberto_128_cinco_blocos.csv) e [as previsões alinhadas](../../analise_qualitativa/norberto_128_previsoes_teste.csv).

**Não são dois treinamentos.** A análise por blocos não reajusta o modelo. Para vincular cada arquivo a seu script, consulte o [mapa dos experimentos](../../MAPA_DOS_EXPERIMENTOS.md).
