# Seminário: Aprendizado por Reforço

CPE727 - Aprendizado Profundo, PEE/COPPE/UFRJ
Michel Morais Ferreira e Thales Curioni Raia

Baseado no livro *Dive into Deep Learning* (D2L), capítulo 17.

```
reinforcement_learning/
├── README.md
├── roteiro.md                   roteiro da apresentação
├── latex/
│   ├── main.tex                 fonte dos slides (Beamer, tema DEXPI)
│   ├── main.pdf                 slides compilados
│   ├── sections/                um arquivo .tex por seção dos slides
│   ├── beamer*DEXPI.sty         arquivos do tema
│   ├── reference.bib            referências usadas nos slides
│   ├── latexmkrc                configuração do latexmk (intermediários em build/)
│   ├── img/                     logo do tema e fotos do slide de aplicações
│   └── figures/                 figuras do tema
└── exemplos/
    ├── codigos.ipynb            exemplos em Python (Value Iteration, Q-Learning e DQN)
    ├── libs.py                  funções do notebook (ambiente, algoritmos e figuras)
    ├── DockerFile               ambiente para rodar o notebook e abrir as páginas HTML
    ├── gridworld_simples.html   gridworld com controle manual e trajetórias aleatórias
    └── gridworld.html           gridworld com Q-Learning e parâmetros ajustáveis
```

## Conteúdo dos slides

1. Introdução: definições de RL, aplicações, comparação com aprendizado supervisionado e não supervisionado
2. Conceitos básicos: agente, ambiente, estado, ação, recompensa, política, episódio, trajetória, exploração vs. explotação
3. Processo de decisão de Markov (MDP)
4. *Value Iteration*
5. Q-Learning
6. *Deep Q-Networks* (DQN)
7. Conclusão
8. Referências

## Slides

Compilam com pdfLaTeX. Com o `latexmk`, os arquivos intermediários vão para `latex/build/`:

```bash
cd latex
latexmk -pdf main.tex
```

Sem o `latexmk`, rode o `pdflatex` duas vezes para gerar o sumário:

```bash
cd latex
pdflatex main.tex
pdflatex main.tex
```

## Exemplos

Todos os exemplos usam o mesmo gridworld dos slides: grade 4×4, início em (0,0), parede em (1,1), mina (−1) em (3,1) e objetivo (+1) em (3,3).

### Notebook

O notebook já está com as saídas, então dá para ler direto no GitHub. Ele roda em CPU em cerca de um minuto.

1. O ambiente e trajetórias aleatórias, com o retorno de cada uma.
2. *Value Iteration* com o modelo conhecido: valores ótimos, política ótima e convergência. Com transições aleatórias, o agente passa a evitar a vizinhança da mina.
3. Q-Learning sem modelo: com ε = 0 o agente fica preso na borda e nunca aprende; com ε = 0,1 chega à mesma política do *Value Iteration*.
4. DQN: rede neural no lugar da tabela, com *experience replay* e *target network*.

### Páginas HTML

Páginas independentes: basta abrir o arquivo no navegador, sem instalar nada.

- `gridworld_simples.html`: o agente é movido pelas setas do teclado, ou o botão "Gerar trajetória" cria um episódio com ações aleatórias. A página mostra o estado, a recompensa, a recompensa acumulada e a trajetória τ = (s₀, a₀, r₁, s₁, …).
- `gridworld.html`: o agente aprende com Q-Learning e política ε-greedy. Dá para ajustar ε, α, γ, a recompensa por passo e a probabilidade de a ação "escorregar" para o lado, e acompanhar a política aprendida e o retorno de cada episódio.

### Como executar

Com Docker:

```bash
cd exemplos
docker build -f DockerFile -t rl-exemplos .
docker run --rm -p 8888:8888 -p 8000:8000 rl-exemplos
```

O notebook fica no link `http://127.0.0.1:8888/...` que aparece no terminal. As páginas HTML ficam em `http://127.0.0.1:8000/gridworld_simples.html` e `http://127.0.0.1:8000/gridworld.html`.

Sem Docker (recomendo usar venv):

```bash
cd exemplos
pip install torch numpy matplotlib jupyter
jupyter notebook codigos.ipynb
```

## Referências

- Zhang, A.; Lipton, Z. C.; Li, M.; Smola, A. J. *Dive into Deep Learning*, capítulo 17. https://d2l.ai/chapter_reinforcement-learning/index.html
- Sutton, R. S.; Barto, A. G. *Reinforcement Learning: An Introduction*, 2. ed. MIT Press, 2018.
- Painter, M.; Brunskill, E. *CS234 Notes – Lecture 1: Introduction to Reinforcement Learning*. Stanford, 2018.
- Mnih, V. et al. *Human-level control through deep reinforcement learning*. Nature, 518, 529–533, 2015.

As demais referências, incluindo as das aplicações, estão em `latex/reference.bib`.
