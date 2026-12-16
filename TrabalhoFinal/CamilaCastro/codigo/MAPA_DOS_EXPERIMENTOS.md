# Mapa dos seis experimentos

Os caminhos abaixo são relativos à raiz de `codigo/`. **Seed 42** designa a execução original; a divisão do corpus permanece fixa com semente 42 mesmo quando a semente de treinamento muda.

| Modelo / execução | Código de treinamento | Script de avaliação | Resultados mais importantes |
|---|---|---|---|
| Regressão logística, original | `codigos/baseline_folha_completo.py` | `ferramentas/avaliar_regressao_teste.py` (adicional) | `analise_qualitativa/regressao_cinco_blocos.csv`, `regressao_previsoes_teste.csv` |
| BiLSTM seed 42 | `codigos/bilstm_folha_completo.ipynb` | avaliação nos notebooks / CSV | `outputs/analise_artigo/resultados_finais.csv` |
| BiLSTM seed 43 | `codigos/bilstm_seed43.ipynb` | notebook | [índice da repetição 43](outputs/repeticoes/bilstm_seed43/README.md); métricas registradas nos notebooks |
| BiLSTM seed 44 | `codigos/bilstm_seed44.ipynb` | notebook + análise no teste | [índice da repetição 44](outputs/repeticoes/bilstm_seed44/README.md); `analise_qualitativa/bilstm_cinco_blocos.csv`, `bilstm_previsoes_teste.csv` |
| BERTimbau Base seed 42 | `codigos/treinar_bertimbau_folha.py` | `codigos/avaliar_bertimbau_teste.py` e `avaliar_bertimbau_cinco_blocos.py` | `analise_qualitativa/bertimbau_cinco_blocos.csv`, `bertimbau_previsoes_teste.csv` |
| BERTimbau Base seed 43 | script principal com semente de treinamento ajustada na execução original | `codigos/avaliar_bertimbau_seed43.py` | logs de avaliação; checkpoint não incluído |
| BERTimbau Base seed 44 | script principal com semente de treinamento ajustada na execução original | `codigos/avaliar_bertimbau_seed44.py` | logs de avaliação; checkpoint não incluído |
| NorBERTo Base longo, seed 42 | `codigos/experimentos_norberto_bertimbau.py` (`--modelo norberto-longo`) | `codigos/avaliar_teste_contexto_longo.py` | `outputs/experimentos_contexto_longo/norberto_base_8192/`; `analise_qualitativa/norberto_longo_*` |
| NorBERTo Base longo, seed 43 | módulo original de treino **não incluído no ZIP** | `codigos/avaliar_norberto_seed43.py` (import ausente no ZIP) | `outputs/repeticoes/seed43/norberto_base_8192/` |
| NorBERTo Base longo, seed 44 | módulo original de treino **não incluído no ZIP** | `codigos/avaliar_norberto_seed44.py` (import ausente no ZIP) | `outputs/repeticoes/seed44/norberto_base_8192/` |
| NorBERTo Base 128, seed 42 | `codigos/experimentos_norberto_bertimbau.py` (`--modelo norberto-128`) | `codigos/avaliar_teste_contexto_longo.py` | `outputs/experimentos_contexto_longo/norberto_base_128/`; `analise_qualitativa/norberto_128_*` |
| BERTimbau hierárquico, seed 42 | **protocolo final:** `codigos/experimentos_norberto_bertimbau.py` (`--modelo bertimbau-hierarquico`) | `codigos/avaliar_teste_contexto_longo.py` | `outputs/experimentos_contexto_longo/bertimbau_hierarquico_completo/`; `analise_qualitativa/bertimbau_hierarquico_*` |

### Por que NorBERTo Base 128 aparece em duas pastas?

É **um único experimento (seed 42)**, registrado em duas etapas. Em [`outputs/experimentos_contexto_longo/`](outputs/experimentos_contexto_longo/README.md) estão a configuração, métricas e previsões originais. Em [`analise_qualitativa/`](analise_qualitativa/) estão as previsões alinhadas entre modelos e os F1 dos **cinco subconjuntos do mesmo teste**, sem novo treinamento.

A expressão **`experimentos_contexto_longo`** nomeia a série de comparação da cobertura textual: o **NorBERTo 128 é a condição de entrada curta**, comparada ao NorBERTo 8192, e não um segundo modelo longo.

### Índice das repetições

A pasta [**`outputs/repeticoes/`**](outputs/repeticoes/README.md) mostra, numa única tabela, **BiLSTM, BERTimbau e NorBERTo nas sementes 42, 43 e 44**, com links para os notebooks ou resultados disponíveis. As pastas da BiLSTM contêm documentação e links; os checkpoints não foram exportados.

### Por que `seed44/norberto_base_8192` está em outra pasta?

A pasta `outputs/repeticoes/seed44/norberto_base_8192/` guarda **a repetição da seed 44**; a execução original é `outputs/experimentos_contexto_longo/norberto_base_8192/`. São experimentos da **mesma arquitetura**, não versões diferentes.

### Scripts exploratórios

`historico_exploratorio/baseline_folha_pt.py` e `historico_exploratorio/treinar_bertimbau_hierarquico.py` são preservados para transparência, **não** indicados como fontes das tabelas finais. Também foram excluídos os diretórios de saída de pilotos `bertimbau_folha_1000`, `bertimbau_folha_256`, `bertimbau_hierarquico_piloto` e `bertimbau_hierarquico_benchmark`.
