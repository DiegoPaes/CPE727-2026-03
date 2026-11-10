# Simulacao do Problema do Bandido de n Bracos

Este projeto implementa o testbed de **10 bracos** descrito em
`problema_n_armed_bandit.md`. O objetivo da simulacao e comparar estrategias de
aprendizado por reforco em tarefas independentes, usando a recompensa media e a
porcentagem de escolhas da acao otima como metricas.

## Como executar

### 1. Instale as dependencias

O calculo exige `numpy`. Os graficos exigem `matplotlib`.

```powershell
python -m pip install numpy matplotlib
```

### 2. Execute o experimento completo

```powershell
python n_armed_bandit_simulation.py
```

O padrao reproduz o testbed descrito no documento: 2.000 tarefas, 10 bracos e
1.000 passos por tarefa.

### 3. Execute uma carga curta

```powershell
python n_armed_bandit_simulation.py --tasks 2 --steps 10 --no-plot
```

Argumentos disponiveis:

- `--tasks`: numero de tarefas independentes.
- `--steps`: numero de passos por tarefa.
- `--seed`: semente da geracao aleatoria.
- `--plot ARQUIVO`: salva os graficos em um arquivo, como `resultado.png`.
- `--no-plot`: nao abre nem salva os graficos.

Durante cada metodo, uma barra ASCII mostra o progresso dos passos diretamente
no terminal e atualiza a mesma linha com `flush=True`:

```text
epsilon-greedy (e=0.1): [##############################] 100.0% | passo 10/10
```

Exemplo:

```powershell
python n_armed_bandit_simulation.py --tasks 500 --steps 1000 --seed 42 --plot resultado.png
```

## Estrutura da simulacao

`n_armed_bandit_simulation.py` esta organizado em quatro partes principais:

1. geracao dos valores reais dos bracos;
2. selecao de uma acao por meio de uma estrategia;
3. amostragem da recompensa; e
4. atualizacao das estimativas da estrategia.

## Ambientes e valores reais dos bracos

Em `run_experiment`, cada tarefa recebe um vetor com 10 valores reais:

```python
true_values = rng.normal(size=(task_count, 10))
```

Esse codigo cria tarefas cujos valores verdadeiros dos bracos sao sorteados de
uma distribucao normal padrao:

```text
q*(a) ~ Normal(0, 1)
```

A acao otima da tarefa e o indice do maior valor verdadeiro:

```python
optimal_actions = np.argmax(true_values, axis=1)
```

## Como a recompensa de uma escolha e definida

Quando uma tarefa escolhe uma acao `a`, o codigo seleciona a media verdadeira
desse braco e amostra uma recompensa:

```python
rewards[step] = rng.normal(
    true_values[np.arange(task_count), actions]
)
```

Na forma matematica usada pelo documento, a recompensa e:

```text
R_t | A_t = a ~ Normal(q*(a), 1)
```

Por isso:

- o parametro de `rng.normal` e o valor verdadeiro do braco escolhido;
- o desvio padrao padrao da distribuicao normal de NumPy e `1`; e
- a recompensa muda a cada tentativa, mesmo que o agente escolha o mesmo braco.

## Como as probabilidades de escolha sao determinadas

### Epsilon-greedy

A funcao `select_action` define a politica epsilon-greedy:

```python
greedy_actions = np.argmax(estimates, axis=1)
random_actions = rng.integers(estimates.shape[1], size=task_count)
explore = rng.random(task_count) < epsilon
return np.where(explore, random_actions, greedy_actions)
```

A probabilidade de exploracao e `epsilon`:

```text
P(A = bruto) = epsilon / n
P(A = gulosa) = 1 - epsilon + epsilon / n
```

Quando `epsilon` e `0.1`, cada um dos 10 bracos tem 1% de chance de ser
selecionado pela exploracao aleatoria. A combinacao com a escolha gulosa faz
com que a acao gulosa tenha aproximadamente 91% de chance de ser escolhida.

No experimento, a configuracao epsilon-greedy usa:

```python
Algorithm("epsilon-greedy (e=0.1)", epsilon=0.1)
```

A variante totalmente gulosa usa `epsilon=0.0`.

### UCB

Para UCB, `select_action` acrescenta um termo de incerteza ao valor estimado:

```python
exploration = ucb_coefficient * np.sqrt(
    np.log(step + 1) / (action_counts + 1e-12)
)
return np.argmax(estimates + exploration, axis=1)
```

A escolha maximiza:

```text
Q(a) + c * sqrt(ln(t) / N(a))
```

Sendo:

- `estimates`: a estimativa `Q(a)`;
- `action_counts`: o numero `N(a)` de vezes em que o braco foi escolhido;
- `ucb_coefficient`: o parametro `c`; e
- `step`: usado para calcular `ln(t)`.

Quanto menor `N(a)`, maior o termo de exploracao. Assim, a probabilidade real
de escolha nao precisa ser sorteada diretamente: UCB determina
deterministicamente a acao com o maior limite superior naquele passo. O arquivo
usa `c = 2` na comparacao.

### Bandidos de gradiente

Os bandidos de gradiente nao mantêm uma estimacao direta de recompensa.
Mantem uma preferencia `H(a)` para cada braco. A funcao `softmax` transforma
essas preferencias em probabilidades:

```python
def softmax(preferences):
    shifted = preferences - preferences.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)
```

Matematicamente:

```text
pi(a) = exp(H(a)) / soma_b exp(H(b))
```

A funcao `run_gradient_bandit` sorteia a acao com base nessas probabilidades:

```python
actions = np.array([
    rng.choice(action_count, p=probabilities[index])
    for index in range(task_count)
])
```

Portanto, a probabilidade de escolher cada braco no mesmo passo e exatamente o
valor correspondente em `probabilities[index]`. Essa probabilidade muda após
a atualizacao das preferencias.

## Atualizacao das estimativas

### Media amostral

Para epsilon-greedy, guloso e UCB, o tamanho do passo depende do numero de
vezes em que a acao foi escolhida:

```python
if algorithm.alpha is None:
    step_sizes = 1.0 / action_counts[
        np.arange(task_count), actions
    ]
else:
    step_sizes = algorithm.alpha

estimates[np.arange(task_count), actions] += step_sizes * (
    rewards[step]
    - estimates[np.arange(task_count), actions]
)
```

A regra com media amostral corresponde a:

```text
Q(a) <- Q(a) + (1 / N(a)) * (R - Q(a))
```

Nos algoritmos com taxa constante, como o conjunto otimista configurado com
`alpha=0.1`, a atualizacao usa:

```text
Q(a) <- Q(a) + 0.1 * (R - Q(a))
```

## Atualizacao dos bandidos de gradiente

O gradiente usa a recompensa media do experimento como linha de base:

```python
baseline += (rewards[step] - baseline) / reward_count
advantages = rewards[step] - baseline
```

A preferencia da acao escolhida aumenta quando a recompensa supera a linha de
base:

```python
preferences[np.arange(task_count), actions] += (
    alpha
    * advantages
    * (1.0 - probabilities[np.arange(task_count), actions])
)
```

As preferencias das acoes nao escolhidas sao reduzidas proporcionalmente a suas
probabilidades:

```python
preferences[unselected_mask] -= (
    alpha
    * advantages[:, np.newaxis].repeat(action_count, axis=1)[unselected_mask]
    * probabilities[unselected_mask]
)
```

A combinacao completa produz maior probabilidade para acoes com recompensa
acima da media e menor probabilidade para acoes com recompensa abaixo da media.

## Valores iniciais otimistas

A variante otimista cria estimativas iniciais iguais a `5`:

```python
Algorithm(
    "otimista (Q1=5)",
    epsilon=0.0,
    initial_value=5.0,
    alpha=0.1,
)
```

Esse valor inicial representa uma expectativa maior que a maioria dos valores
verdadeiros sorteados de `Normal(0, 1)`. Como a recompensa real desaponta essa
estimativa, o agente tende a visitar os demais bracos antes de se estabilizar.

## Metricas registradas

A cada passo, o codigo calcula:

- `rewards[step]`: recompensa media das tarefas naquele passo;
- `optimal[step]`: proporcao de tarefas em que a acao otima foi escolhida.

Os graficos mostram tres perspectivas:

- recompensa media por passo;
- recompensa acumulada por passo; e
- porcentagem de escolha da acao otima por passo.

A recompensa acumulada e calculada a partir da recompensa media:

```python
cumulative_rewards = np.cumsum(rewards)
axes[1].plot(cumulative_rewards, label=name)
```

Assim, o ultimo ponto representa a soma das recompensas medias ao longo de todos
os passos ate aquele momento. Depois da execucao, a proporcao da acao otima e
convertida para porcentagem:

```python
axes[2].plot(100.0 * optimal, label=name)
```

## Estrategias comparadas

A funcao `run_experiment` configura cinco estrategias:

| Estrategia | Configuracao principal |
|---|---|
| epsilon-greedy | `epsilon = 0.1` |
| Gulosa | `epsilon = 0.0` |
| Inicializacao otimista | `Q1 = 5`, `epsilon = 0.0`, `alpha = 0.1` |
| UCB | `c = 2` |
| Gradiente | `alpha = 0.1` |

Todas usam a mesma distribuicao dos valores reais dentro de uma execucao, mas
recebem sequencias de recompensas independentes conforme as acoes escolhidas.
