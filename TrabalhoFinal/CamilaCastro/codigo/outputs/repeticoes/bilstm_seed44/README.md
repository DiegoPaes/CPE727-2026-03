# BiLSTM — repetição seed 44

**Experimento realizado. Não é um modelo ausente.**

- **Código de treinamento e avaliação:** [`codigos/bilstm_seed44.ipynb`](../../../codigos/bilstm_seed44.ipynb).
- **Semente de treinamento:** 44. **Semente da divisão dos dados:** 42 (fixa).
- **Teste reservado:** acurácia **91,92%**; F1 macro **91,96%**.
- **Previsões individuais:** [`analise_qualitativa/bilstm_previsoes_teste.csv`](../../../analise_qualitativa/bilstm_previsoes_teste.csv).
- **F1 nos cinco blocos do mesmo teste:** [`analise_qualitativa/bilstm_cinco_blocos.csv`](../../../analise_qualitativa/bilstm_cinco_blocos.csv).
- **Checkpoint:** salvo originalmente no CDI, mas **não foi incluído neste repositório**.

**Atenção:** os cinco blocos são subconjuntos disjuntos do teste **avaliados com a seed 44 já treinada**. Não representam novas seeds nem retreinamento. [Voltar ao índice das repetições](../README.md).