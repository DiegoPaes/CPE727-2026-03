# AGENTS.md

## 🎯 Visão Geral do Projeto
- **Ambiente**: Python 3.13+
- **Descrição**: Este projeto visa desenvolver uma estratégia de controle inteligente e seguro para Conversores Multiníveis Modulares (MMC) baseada no algoritmo de Aprendizado por Reforço Profundo PPO-EAL (Exact Augmented Lagrangian Proximal Policy Optimization). A abordagem formula a operação do conversor como um Processo de Decisão de Markov Restrito (CMDP), no qual uma rede neural profunda recebe as correntes de saída e suas referências, as correntes circulantes harmônicas de 2ª ordem, as correntes dos braços e as tensões nos capacitores dos submódulos, e decide a cada 50 µs o estado de chaveamento de cada submódulo Full-Bridge (−1, 0 ou +1). O objetivo é otimizar o rastreamento da corrente alternada enquanto se garante a satisfação das restrições físicas operacionais de oscilação das tensões nos capacitores flutuantes e de limitação das correntes circulantes.

## ⚙️ Pipeline de Treino (`main.py`)
1. **Ambiente** (`src/MMCEnv.py` + `src/MMC_equations.py`): mesma planta do modelo no PSIM. Cada decisão de 50 µs é integrada com um único passo RK4 de 50 µs (as chaves só mudam nos instantes de decisão; o resultado é igual ao de 50 passos de 1 µs e cerca de 17 vezes mais rápido). Cada episódio começa com tensões dos capacitores sorteadas (desvio individual e desvio comum por braço) e com amplitude e fase da referência sorteadas.
2. **Observação** (monofásico, 46 entradas, nesta ordem): erro de corrente, referência, referência em quadratura (+90°), 2ª harmônica da corrente circulante, corrente do braço superior, corrente do braço inferior, desvio de cada capacitor `(v_C/V_base − 1)·10` e a posição (rank) de cada capacitor dentro do seu braço, de 0 a 1. As redes padronizam as entradas com estatísticas fixas (`ObservationNormalizer`), salvas no `state_dict`.
3. **Pré-treino por imitação** (em `src/ppo_eal_training.py`): o ator imita o controlador clássico `ClassicalMMCController` de `src/MMCEnv.py` (controle de corrente, de energia e da corrente circulante, NLM e sorting) por behavior cloning seguido de DAgger.
4. **Ajuste fino PPO-EAL** (`src/ppo_eal_training.py`): parte do ator imitado, com aquecimento dos críticos nas primeiras iterações; os críticos continuam treinando quando o ator para por KL; a vantagem de um custo é zerada quando o rollout não tem nenhuma violação desse custo. O treino dura `TRAINING_TIME_BUDGET_HOURS` (4 h, contando a imitação) ou `TRAINING_EPISODES` iterações, o que vier primeiro.
5. **Seleção e validação**: avaliações determinísticas periódicas em quatro casos de 0,2 s: dois com os capacitores partindo de 800 V e dois de recuperação, partindo de capacitores desequilibrados. Um ator só é aceito se cumprir as tolerâncias de custo nos casos nominais, a tolerância de C2 nos casos de recuperação e, nesses casos, tiver C1 até 5 % acima do controlador clássico. Entre os aceitos, fica o de menor erro RMS médio. O melhor ator é salvo em `models/` e validado por 0,6 s, o tempo da simulação no PSIM.
- **Convenção temporal**: a decisão no instante `t_k` usa as medições e a referência guardada antes do passo; o erro e a recompensa comparam a referência de `t_k` com a corrente em `t_{k+1}`. O C Block do PSIM deve seguir a mesma convenção.
- **Threads do PyTorch**: a coleta dos rollouts e as avaliações (uma observação por vez) usam 1 thread; o behavior cloning e a atualização PPO (em lotes) usam todas as threads da CPU.

## 🛠️ Comandos Essenciais
- **Executar o projeto**: `python main.py`
- **Instalar dependências**: `pip install -r requirements.txt`
- **Executar testes**: `pytest`
- **Formatação de código**: `black .` / `ruff format`

## 🛡️ Guardrails e Regras Críticas
- **NÃO utilize Type Hints**: Este projeto não adota tipagem estática (recursos como `def func(x: int) -> str:` são proibidos). Mantenha o código no estilo Python dinâmico tradicional.
- **NÃO envie código sem Docstrings**: Toda classe, método e função criada ou modificada deve ser obrigatoriamente documentada.
- **NÃO mude a estrutura de pastas**: Antes de criar novos diretórios raiz, peça autorização.
- **ATUALIZAR continuamente as dependências**: Toda vez que uma nova depedência for importada ou deixada de ser usada no projeto, atualize em `requirements.txt`.

## 📝 Padrões de Código e Documentação
- **Estilo de Código**: Siga estritamente a **PEP 8** (nomes de variáveis/funções em `snake_case`, classes em `PascalCase`).
- **Padrão de Docstring**: Utilize o formato Google Style para documentar os argumentos e retornos textualmente.
- **Exemplo Obrigatório de Estrutura**:
  ```python
  class ProcessadorDados:
      """
      Responsável pelo tratamento e limpeza de payloads brutos.
      """

      def filtrar_valores(self, dados, limite):
          """
          Filtra uma lista de dicionários com base em um valor limite.

          Args:
              dados: Lista de dicionários contendo as informações.
              limite: Valor numérico inteiro para corte.

          Returns:
              Lista filtrada apenas com os registros acima do limite.
          """
          pass
  ```

## 📂 Estrutura do Repositório
- `src/` -> Código-fonte principal do projeto
- `tests/` -> Testes unitários e de integração
- `models/` -> Modelos treinados (`*_imitacao.pt`, `*_ultima_iteracao.pt` e o melhor modelo)
- `checkpoints/` -> Checkpoints periódicos do PPO-EAL
- `requirements.txt` -> Manifesto de dependências externas
