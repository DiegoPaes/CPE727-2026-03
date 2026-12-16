# Repetições de treinamento — sementes 43 e 44

**As três redes neurais centrais foram treinadas nas sementes 42, 43 e 44.** Esta pasta organiza as **repetições 43 e 44**; a seed 42 é a execução original, cujos resultados estão nas pastas principais de cada modelo.

> Atenção: **ausência de checkpoint ou CSV aqui não significa ausência de treinamento**. O repositório não inclui checkpoints pesados, e os experimentos foram salvos por rotinas diferentes.

| Modelo | Seed 43 | Seed 44 | Onde estão os códigos |
|---|---|---|---|
| **BiLSTM** | [documentação e resultado](bilstm_seed43/README.md) | [documentação e resultado](bilstm_seed44/README.md) | [notebook 43](../../codigos/bilstm_seed43.ipynb) e [notebook 44](../../codigos/bilstm_seed44.ipynb) |
| **BERTimbau Base** | [metadados](bertimbau_seed43/) | [metadados](bertimbau_seed44/) | [treinamento](../../codigos/treinar_bertimbau_folha.py), [avaliação 43](../../codigos/avaliar_bertimbau_seed43.py), [avaliação 44](../../codigos/avaliar_bertimbau_seed44.py) |
| **NorBERTo Base longo (8192)** | [resultados seed 43](seed43/norberto_base_8192/) | [resultados seed 44](seed44/norberto_base_8192/) | [experimentos](../../codigos/experimentos_norberto_bertimbau.py), [avaliação 43](../../codigos/avaliar_norberto_seed43.py), [avaliação 44](../../codigos/avaliar_norberto_seed44.py) |

## F1 macro no teste reservado (11.971 notícias)

| Modelo | Seed 42 (original) | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| BiLSTM | 91,42% | 91,31% | 91,96% |
| BERTimbau Base | 95,08% | 95,35% | 95,35% |
| NorBERTo longo | 96,64% | 96,88% | 96,69% |

**Origem:** logs salvos nos notebooks, métricas exportadas e Tabela 4 do artigo. As partições de treino/validação/teste permaneceram fixas (divisão seed 42). As seeds 43/44 variaram a inicialização do treinamento.

**Limitações:** os checkpoints não foram incluídos. Os resultados completos das seeds 43/44 de BERTimbau não estavam no ZIP original, e os módulos originais específicos de treinamento do NorBERTo 43/44 também não foram exportados. Consulte o [mapa dos experimentos](../../MAPA_DOS_EXPERIMENTOS.md).

**Nota:** os *cinco blocos* em `analise_qualitativa/` são **subconjuntos do teste**, não cinco novas execuções de treinamento.