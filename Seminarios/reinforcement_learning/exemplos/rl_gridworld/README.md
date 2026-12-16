# Exemplos de aprendizado por reforço em FrozenLake

Este projeto apresenta Value Iteration, Q-Learning tabular e Deep Q-Networks (DQN) no ambiente estocástico FrozenLake 4x4 do Gymnasium. A interface Streamlit permite configurar os experimentos e visualizar métricas, políticas aprendidas e curvas de treinamento.

## Executar com Docker

Construa a imagem e inicie a aplicação nesta pasta:

```bash
docker build -t rl-gridworld .
docker run --rm -p 8501:8501 rl-gridworld
```

Abra <http://localhost:8501>.

## Executar localmente

Crie um ambiente virtual, instale as depend\u00eancias para CPU e inicie o Streamlit:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
streamlit run app.py
```

Os exemplos também podem ser executados individualmente:

```bash
python value_iteration.py
python q_learning.py
python dqn.py
```

## Estrutura

| Arquivo | Responsabilidade |
| --- | --- |
| `app.py` | Interface Streamlit e exibição dos resultados |
| `value_iteration.py` | Planejador baseado no modelo de transição |
| `q_learning.py` | Implementação tabular de Q-Learning |
| `dqn.py` | DQN em PyTorch, replay buffer e rede-alvo |
| `rl_utils.py` | Ambiente, avaliação, formatação da politica e tipos compartilhados |
| `visualization.py` | Gráficos de politica, valores e curvas de aprendizado |
| `Dockerfile` | Imagem do Streamlit para CPU |

O fator de desconto, a semente e o tamanho do treinamento são configuráveis na interface. Os demais hiperparâmetros estao documentados nas classes `ValueIterationConfig`, `QLearningConfig` e `DQNConfig`. Q-Learning e DQN tratam o truncamento por limite de tempo como fim da coleta do epis\u00f3dio e ainda usam o valor do pr\u00f3ximo estado no alvo; estados terminais verdadeiros nao usam bootstrap.
