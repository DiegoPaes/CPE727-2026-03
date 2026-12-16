# Previsão Probabilística de Eventos de Lucro e Perda no Mercado Acionário Brasileiro Utilizando Redes Neurais Recorrentes e Calibração Probabilística

## Identificação

- **Autor:** Diego Silva Paes
- **Instituição:** COPPE/UFRJ
- **Disciplina:** Aprendizado Profundo
- **Trabalho:** Artigo científico

## Objetivo

Avaliar arquiteturas neurais recorrentes na previsão probabilística de eventos de lucro, perda e encerramento por prazo no mercado acionário brasileiro, considerando diferentes métodos de calibração probabilística.

## Notebooks

### 1. Pipeline principal experimental completo

- Aquisição dos dados pelo Yahoo Finance.
- Validação e tratamento das séries financeiras.
- Engenharia de atributos.
- Rotulagem pelo Método das Três Barreiras.
- Treinamento de modelos de Machine Learning e Deep Learning.
- Otimização de hiperparâmetros com Optuna.
- Calibração probabilística.
- Análise de incerteza ID/OOD.
- Explicabilidade utilizando SHAP.
- Simulação financeira e avaliação estatística.

[Acessar notebook V6.1.1](notebooks/B3_Prob_Forecast_End_to_End.ipynb)

### 2. Auditoria científica complementar

- Platt Scaling One-vs-All.
- Comparação dos calibradores.
- Autocovariância.
- Benchmark de inferência em GPU.
- Testes estatísticos específicos das hipóteses científicas.

[Acessar notebook V6.1.2](notebooks/B3_Prob_Forecast_Auditoria_Complementar.ipynb)

## Instruções de execução

1. Abrir o notebook principal no Google Colab.
2. Selecionar um ambiente de execução com GPU.
3. Autorizar o acesso ao Google Drive.
4. Executar as células em ordem.
5. Após a conclusão, executar o notebook V6.1.2.

O notebook de auditoria reutiliza os checkpoints e dados preparados pelo notebook principal, sem necessidade de novo treinamento dos modelos-base.

## Limitações

Os resultados referentes ao período de teste de 2026 possuem caráter exploratório. Os experimentos não demonstraram superioridade estatística consistente após a correção de Holm.
