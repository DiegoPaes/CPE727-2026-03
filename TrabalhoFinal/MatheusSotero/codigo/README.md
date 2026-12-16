# Controle de MMC com PPO-EAL

## Finalidade

Este projeto simula e treina uma política de controle para um conversor
modular multinível (MMC) com submódulos Full-Bridge. A planta modela os braços
do conversor, os capacitores, o elo CC e a carga CA. O controlador decide
diretamente o estado de cada submódulo, sem um modulador intermediário: para
cada um dos 20 submódulos da fase, escolhe entre `-1`, `0` e `+1` a cada
`50 µs`.

Na prática, o agente tenta fazer a corrente de saída seguir uma referência
senoidal enquanto mantém as tensões dos capacitores equilibradas e limita a
componente de segunda harmônica da corrente circulante. A recompensa mede o
erro de rastreamento; o PPO-EAL trata o ripple dos capacitores e a corrente
circulante como custos de restrição.

O treinamento combina duas etapas. Primeiro, um controlador clássico baseado
em controle de corrente e energia, modulação por níveis mais próximos (NLM) e
ordenação das tensões dos capacitores fornece exemplos para behavior cloning e
DAgger. Depois, PPO-EAL ajusta a política imitada. Referências e tensões
iniciais dos capacitores são variadas entre episódios; avaliações determinísticas
periódicas selecionam e salvam o melhor ator.

O passo a passo técnico, incluindo decisões de projeto, resultados medidos e
limitações, está em
[versao-com-imitacao-passo-a-passo.md](versao-com-imitacao-passo-a-passo.md).

## Organização Do Código

- `main.py` treina e avalia um perfil por execução.
- `run_experiments.py` coordena os três perfis e a validação final.
- `src/` contém as equações da planta, o ambiente Gymnasium, o controlador
  clássico, as redes, PPO-EAL, imitação e validação.
- `tests/` contém testes automatizados e exemplos de simulação/validação.
- `testbench/` contém um experimento separado de bandido de `n` braços; ele
  não faz parte do treinamento MMC nem é iniciado pelo Dockerfile.
- `models/` contém modelos treinados e os novos checkpoints gerados.

## Perfis De Treinamento

O orquestrador executa os três perfis sequencialmente:

| Perfil | Arquitetura | `weight_decay` | Parada antecipada |
| --- | --- | ---: | --- |
| `model1` | MLP | `0` | Desativada |
| `model2` | MLP | `1e-3` | Recompensa `2e-4`, custos `1e-4` |
| `model3` | Autoencoder com classificador | `1e-3` | Recompensa `2e-4`, custos `1e-4` |

Cada execução tem limite configurado de 4,5 horas ou 1.500 iterações PPO,
valendo o limite atingido primeiro. O tempo do pipeline pode chegar a cerca de
13,5 horas para os três perfis, além de variações de duração e processamento
dos resultados. A rotina foi preparada para rodar uma execução por vez; não
desligue nem suspenda o computador durante o treinamento.

Também é possível executar um perfil diretamente, sem iniciar os outros:

```powershell
docker run --rm `
  -v "${PWD}/models:/app/models" `
  -v "${PWD}/logs:/app/logs" `
  -v "${PWD}/checkpoints:/app/checkpoints" `
  ppo-eal-mmc python main.py --profile model1 --run-id teste-model1
```

Os perfis aceitos são `model1`, `model2` e `model3`. Sem `--profile`,
`main.py` usa `model3`.

## Executar Com Docker

É necessário ter Docker Desktop instalado e em execução com suporte a
containers Linux. No PowerShell, abra esta pasta:

```powershell
cd "TrabalhoFinal/MatheusSotero/codigo"
```

Construa a imagem:

```powershell
docker build -t ppo-eal-mmc .
```

Execute o pipeline completo. O comando padrão treina `model1`, `model2` e
`model3`, nessa ordem, e valida os três melhores checkpoints ao final:

```powershell
docker run --rm `
  -v "${PWD}/models:/app/models" `
  -v "${PWD}/logs:/app/logs" `
  -v "${PWD}/checkpoints:/app/checkpoints" `
  -v "${PWD}/results:/app/results" `
  ppo-eal-mmc
```

Os mounts mantêm no computador os pesos, checkpoints, logs e resultados,
mesmo depois que o container termina. O identificador de cada execução é
acrescentado ao nome dos checkpoints, para distinguir novos treinos dos
arquivos que já estavam em `models/`.

Para conferir a interface sem iniciar o treinamento:

```powershell
docker run --rm ppo-eal-mmc python run_experiments.py --help
```

## Modelos Já Disponíveis

O diretório `models/` já contém os três modelos treinados e usados pela validação padrão:

- `MLP.pt`: MLP sem regularização L2;
- `MLP+Regulação.pt`: MLP com regularização L2;
- `Autoencoder+Classificador.pt`: autoencoder com classificador.

Há também checkpoints antigos de outros experimentos. Eles não fazem parte da
lista padrão de validação.

## Validar Os Modelos Existentes

A validação pode ser executada isoladamente, sem rodar os treinamentos. A
configuração padrão lê os três arquivos acima em `models/`, executa também o
controlador clássico como referência e testa duas amplitudes: `1,1 p.u.`
(`110 A`) e `0,5 p.u.` (`50 A`). Cada caso simula `0,6 s`.

```powershell
docker run --rm `
  -v "${PWD}/models:/app/models" `
  -v "${PWD}/results:/app/results" `
  ppo-eal-mmc python src/validate_mmc_models.py
```

Para validar outros checkpoints, passe seus caminhos dentro do container:

```powershell
docker run --rm `
  -v "${PWD}/models:/app/models" `
  -v "${PWD}/results:/app/results" `
  ppo-eal-mmc python src/validate_mmc_models.py `
  models/MLP.pt `
  models/MLP+Regulação.pt `
  models/Autoencoder+Classificador.pt
```

O validador escreve em `results/`:

- um CSV com acomodação, ripple médio e seu maior desvio, desvio da corrente
  circulante filtrada e THD-F médio das correntes de carga;
- um arquivo Markdown com a tabela dessas métricas;
- PDFs de rastreamento, erro de corrente, correntes circulantes, tensões de
  saída e dos braços, ripple e tensões dos capacitores, e custos de segurança.

Os nomes dos arquivos incluem data e hora. Ao validar outros checkpoints, use
os caminhos desses artefatos no host dentro da pasta `results/`.
