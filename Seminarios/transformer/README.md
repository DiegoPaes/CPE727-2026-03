# Seminário: Transformer

CPE727 - Aprendizado Profundo, PEE/COPPE/UFRJ - 
Camila Bueno, Heiner López, 08/12/2026

Seminário sobre *Transformer* - Vaswani, A. et al. (2017). Attention Is All You Need: Introdução, Transformer, Arquitetura Geral, Attention, Componentes Arquiteturais, Encoder, Decoder, Resultados atingidos, Limitações do Transformer, Variantes e extensões do Transformer, Evolução dos Transformers.

```
transformer/
├── README.md
├── slides.pdf   Slides do seminário
├── slides.zip   Fonte dos slides (Beamer)
└── exemplos/
    ├── UNIVERSITY OF AMSTERDAM - Transformers and Multi-Head Attention. ipyinb
    └── STANFORD UNIVERSITY - Hugging Face Transformers Tutorial.ipynb
```

## Slides

O PDF é a versão apresentada. O fonte LaTeX (Beamer) está no `.zip`: basta descompactar e compilar o `main.tex` da raiz, ou enviar o `.zip` para o Overleaf.

## Exemplos

**UNIVERSITY OF AMSTERDAM - Tutorial - Transformers and Multi-Head Attention**

Este caderno da Universidade de Amsterdã (UvA) é um tutorial em PyTorch e PyTorch Lightning que implementa o Transformer "à mão": atenção por produto escalar escalado, atenção multi-cabeça, bloco e pilha de encoders, codificação posicional e aquecimento da taxa de aprendizado. Depois aplica o modelo em duas tarefas: inverter uma sequência de números e detectar a anomalia em um conjunto de imagens do CIFAR100, usando características da ResNet34. Em ambas, visualiza os mapas de atenção para interpretar o que o modelo aprendeu.

| Seção | O que mostra |
|---|---|
| 1. Introdução e configuração | Objetivo do tutorial, importações e download dos modelos pré-treinados |
| 2. Arquitetura Transformer | Visão geral do que será implementado do zero |
| 3. O que é atenção? | Ideia de atenção como média ponderada de valores |
| 4. Atenção por produto escalar escalado | Cálculo com Q, K e V, escalonado por √d_k, com exemplo numérico |
| 5. Atenção multi-cabeça  | Várias cabeças em paralelo e equivariância a permutações |
| 6. Encoder do Transformer | Bloco com atenção, MLP, resíduos e normalização, empilhado em N camadas |
| 7. Codificação posicional | Ondas seno e cosseno que informam a posição dos elementos |
| 8. Aquecimento da taxa de aprendizado | Escalonador que sobe a taxa e depois a reduz com cosseno |
| 9. Módulo PyTorch Lightning | Encapsula modelo, perda e otimizador para treinar |
| 10. Experimentos | Apresenta as duas tarefas do tutorial |
| 11. Sequência para sequência | Inverter números: dados, treino e mapa de atenção |
| 12. Detecção de anomalia em conjuntos | Achar a imagem diferente no CIFAR100 com ResNet34, cerca de 94% de acerto |

**STANFORD UNIVERSITY - Hugging Face Transformers Tutorial**

Este caderno do curso CS224N de Stanford (edição 2026) é um tutorial prático da biblioteca Hugging Face Transformers. Mostra como carregar tokenizadores e modelos pré-treinados (exemplo de análise de sentimento), como ajustá-los (fine-tuning) com o conjunto IMDB, e como gerar texto, usar pipelines e prever palavras mascaradas.

| Seção | O que mostra |
|---|---|
| 1. Introdução | Instalação das bibliotecas |
| 2. Uso do Hugging Face Transformer | Exemplo de análise de sentimento |
| 3. Fine-tuning | Carregar dataset e treinamento |
| 4. Callbacks | Registro de logs e parada antecipada |
| 5. Dicas práticas  | Fine-tuning |
| 6. Apêndice 0 | Geração de texto |
| 7. Apêndice 1 | Conjuntos de dados personalizados |
| 8. Apêndice 2 | Pipelines |
| 9. Apêndice 3 | Modelagem de linguagem mascarada |


## Referências principais

**[1]** Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. Disponível em: https://arxiv.org/abs/1706.03762
**[2]** Smola, A. et al. (2026). Dive into Deep Learning. Cambridge University Press. Disponível em: https://d2l.ai/
**[3]** Bishop, C. M.; Bishop, H. (2024). Deep Learning: Foundations and Concepts. Springer. Disponível em: https://www.bishopbook.com
**[4]** Jurafsky, D.; Martin, J. H. Speech and Language Processing. 3rd ed. draft. Disponível em: https://web.stanford.edu/jurafsky/slp3/
**[5]** Stanford University (2026). CS224N: Natural Language Processing with Deep Learning. Disponível em: https://web.stanford.edu/class/cs224n/