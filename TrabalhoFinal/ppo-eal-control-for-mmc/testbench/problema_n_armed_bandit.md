# O Problema do Bandido de $n$ Braços (*$n$-Armed Bandit Problem*)
## Fundamentos Teóricos, Algoritmos e Guia de Implementação de Simulação

---

## 1. Introdução e Definição do Problema

O **Problema do Bandido de $n$ Braços** (*$n$-armed bandit problem*) é a formulação clássica para estudar o aspecto **evaluativo** do Aprendizado por Reforço em um ambiente simplificado e **não associativo** (isto é, em uma situação com apenas um único estado) [24, 25].

### 1.1 Analogia e Formulação Matemática
A denominação deriva da analogia com uma máquina caça-níqueis tradicional ("bandido de um braço"), mas que possui $n$ alavancas operáveis simultaneamente [25]. 

* **Espaço de Ações:** Em cada passo de tempo discreto $t = 1, 2, 3, \dots$, o agente seleciona uma ação $A_t \in \{1, 2, \dots, n\}$ [25].
* **Sinal de Recompensa:** Após selecionar a ação $A_t$, o ambiente fornece uma recompensa numérica $R_t$ obtida de uma distribuição de probabilidade estocástica dependente da ação escolhida [25].
* **Valor Verdadeiro da Ação:** Cada ação $a$ possui uma recompensa esperada (média) denotada por $q_*(a)$:
  $$q_*(a) \doteq \mathbb{E}[R_t \mid A_t = a]$$
* **Objetivo do Agente:** Maximizar o acúmulo total de recompensas ao longo de um determinado horizonte temporal $T$ (por exemplo, ao longo de $T = 1000$ passos) [25].

---

### 1.2 O Dilema da Exploração vs. Explotação (*Exploration-Exploitation Dilemma*)

Se o agente conhecesse antecipadamente os valores exatos $q_*(a)$ para todas as ações, a solução seria trivial: bastaria selecionar sempre a ação com o maior valor médio. No entanto, assume-se que $q_*(a)$ é desconhecido e precisa ser estimado a partir das experiências de tentativa e erro [25].

Em qualquer passo de tempo $t$, o agente mantém estimativas $Q_t(a)$ para os valores das ações. A ação que possui a maior estimativa atual é chamada de **ação gulosa** (*greedy action*) [25]:

1. **Explotação (*Exploitation*):** Selecionar a ação gulosa atual para maximizar a recompensa imediata no passo presente [25].
2. **Exploração (*Exploration*):** Selecionar uma ação não gulosa para obter dados sobre ações incertas, melhorando a precisão das estimativas $Q_t(a)$ para o futuro [25].

Como uma única tomada de decisão não pode explorar e explotar ao mesmo tempo, surge o conflito fundamental entre exploração e explotação [26].

---

## 2. Métodos de Estimativa do Valor da Ação

### 2.1 Método da Média Amostral (*Sample-Average Method*)

A forma mais direta de estimar o valor de uma ação $a$ é calcular a média aritmética das recompensas recebidas sempre que essa ação foi selecionada [26]:

$$Q_t(a) \doteq \frac{\text{Soma das recompensas obtidas pela ação } a \text{ antes de } t}{\text{Número de vezes que a ação } a \text{ foi selecionada antes de } t} = \frac{\sum_{i=1}^{t-1} R_i \cdot \mathbb{I}(A_i = a)}{\sum_{i=1}^{t-1} \mathbb{I}(A_i = a)}$$

Pela Lei dos Grandes Números, conforme $N_t(a) \to \infty$, a estimativa $Q_t(a)$ converge para o valor real $q_*(a)$ [27].

---

### 2.2 Regra de Atualização Incremental

Armazenar o histórico completo de recompensas na memória torna-se ineficiente. Reescrevendo a média de forma incremental para a $k$-ésima recompensa $R_k$ de uma dada ação [30]:

$$Q_{k+1} = Q_k + \frac{1}{k} \left[ R_k - Q_k \right]$$

Essa equação exemplifica a estrutura padrão de aprendizado por reforço [30]:

$$\text{NovaEstimativa} \leftarrow \text{EstimativaAnterior} + \text{TamanhoPasso} \times \left[ \text{Alvo} - \text{EstimativaAnterior} \right]$$

Onde a diferença $[R_k - Q_k]$ representa o **erro de estimativa** [30].

---

### 2.3 Problemas Não Estacionários e Taxa de Aprendizado Constante

Em ambientes não estacionários — nos quais as distribuições de recompensa $q_*(a)$ mudam ao longo do tempo —, é adequado atribuir maior peso às recompensas mais recentes [31]. Substitui-se o parâmetro variável $\frac{1}{k}$ por uma taxa de aprendizado constante $\alpha \in (0, 1]$ [31]:

$$Q_{k+1} = Q_k + \alpha \left[ R_k - Q_k \right]$$

Isso resulta em uma média ponderada exponencialmente decrescente, onde a importância das recompensas passadas decai exponencialmente a uma taxa de $(1-\alpha)$ [31].

---

## 3. Algoritmos e Estratégias de Seleção de Ações

### 3.1 Seleção Gulosa (*Greedy*) e $\epsilon$-Gulosa ($\epsilon$-Greedy)

* **Seleção Gulosa ($\epsilon = 0$):** Escolha determinística da ação com maior estimativa atual [27]:
  $$A_t \doteq \arg\max_a Q_t(a)$$
* **Seleção $\epsilon$-Gulosa:** Com probabilidade $1 - \epsilon$, escolhe a ação gulosa; com probabilidade $\epsilon$, escolhe uma ação aleatoriamente entre todas as $n$ opções disponíveis com igual probabilidade [27].

---

### 3.2 Valores Iniciais Otimistas (*Optimistic Initial Values*)

Inicializar as estimativas $Q_1(a)$ com valores muito superiores às recompensas reais esperadas (por exemplo, $Q_1(a) = +5$ em um problema onde as recompensas reais têm média 0) força o agente a explorar [33]. Ao selecionar qualquer ação, a recompensa recebida será inferior à estimativa otimista, "decepcionando" o agente e induzindo-o a testar todas as outras ações sucessivamente até que as estimativas se estabilizem [33].

---

### 3.3 Limite Superior de Confiança (*Upper Confidence Bound - UCB*)

Em vez de explorar aleatoriamente como o método $\epsilon$-greedy, a estratégia UCB seleciona ações considerando a incerteza de suas estimativas [34]:

$$A_t \doteq \arg\max_a \left[ Q_t(a) + c \sqrt{\frac{\ln t}{N_t(a)}} \right]$$

* $t$: número total de passos decorridos.
* $N_t(a)$: número de vezes que a ação $a$ foi escolhida.
* $c > 0$: parâmetro de exploração que controla o nível de incerteza tolerado.

O termo de raiz quadrada mede a incerteza/variabilidade da estimativa da ação $a$. Conforme uma ação é pouco escolhida, seu $N_t(a)$ permanece pequeno e o termo de incerteza cresce, forçando a exploração [34].

---

### 3.4 Algoritmo de Bandidos de Gradiente (*Gradient Bandit*)

Em vez de estimar valores diretos $Q(a)$, aprende-se uma **preferência numérica** $H_t(a)$ para cada ação [34, 35]. As probabilidades de seleção são calculadas via função Softmax [35]:

$$\pi_t(a) \doteq \mathbb{P}(A_t = a) = \frac{e^{H_t(a)}}{\sum_{b=1}^{n} e^{H_t(b)}}$$

Após executar a ação $A_t$ e receber a recompensa $R_t$, as preferências são atualizadas por ascensão de gradiente estocástico [35]:

$$H_{t+1}(A_t) = H_t(A_t) + \alpha (R_t - \bar{R}_t) (1 - \pi_t(A_t))$$
$$H_{t+1}(a) = H_t(a) - \alpha (R_t - \bar{R}_t) \pi_t(a), \quad \forall a \neq A_t$$

onde $\bar{R}_t$ é a média escalar de todas as recompensas recebidas até o momento, atuando como linha de base (*baseline*) [35].

---

## 4. O Testbed de 10 Braços (*10-armed Testbed*)

Para comparar o desempenho empírico dos diferentes algoritmos, Sutton & Barto utilizam o **10-armed testbed** [27]:

1. **Estrutura das Tarefas:** Um conjunto de $2.000$ tarefas independentes de bandidos de 10 braços geradas aleatoriamente [27].
2. **Valores Reais:** Para cada tarefa, o valor verdadeiro $q_*(a)$ de cada um dos $n=10$ braços é sorteado de uma distribuição normal Gaussiana padrão $\mathcal{N}(0, 1)$ [27].
3. **Recompensa Estocástica:** Quando a ação $A_t$ é selecionada no passo $t$, a recompensa real $R_t$ é amostrada de uma distribuição normal com média $q_*(A_t)$ e variância $1$: $R_t \sim \mathcal{N}(q_*(A_t), 1)$ [27].
4. **Execução e Métricas:** Cada algoritmo é submetido a $T = 1000$ passos de tempo em cada uma das $2.000$ tarefas [27]. Avalia-se:
   * **Recompensa Média a cada passo** (média sobre as $2.000$ execuções).
   * **Porcentagem de Escolha da Ação Ótima** ($\% \text{ de vezes que } A_t = \arg\max_a q_*(a)$).

---

