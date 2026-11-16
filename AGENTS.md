# AGENTS.md

## 🎯 Visão Geral do Projeto
- **Ambiente**: Python 3.13+
- **Descrição**: Este projeto visa desenvolver uma estratégia de controle inteligente e seguro para Conversores Multiníveis Modulares (MMC) baseada no algoritmo de Aprendizado por Reforço Profundo PPO-EAL (Exact Augmented Lagrangian Proximal Policy Optimization). A abordagem formula a operação do conversor como um Processo de Decisão de Markov Restrito (CMDP), no qual uma rede neural profunda atua como controlador de nível superior recebendo as correntes trifásicas de saída, as correntes circulantes harmônicas de 2ª ordem, as tensões nos capacitores dos submódulos e as correntes de referência. A partir desses estados, a rede sintetiza continuamente as tensões de referência de modo diferencial e comum para o modulador, otimizando o rastreamento de corrente alternada e a redução da THD, enquanto garante a satisfação estrita das restrições físicas operacionais de oscilação das tensões nos capacitores flutuantes e limitação das correntes circulantes.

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
- `requirements.txt` -> Manifesto de dependências externas
