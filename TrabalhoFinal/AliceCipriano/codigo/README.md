# Código — O papel do embedding em testes conformais para dados sintéticos

Alice Cipriano Blanco Dominguez · CPE727 Aprendizado Profundo (2026/03) · PEE/COPPE/UFRJ

## Descrição

Testes conformais de *precision*, *recall* e *authenticity* avaliam um conjunto sintético comparando distâncias ao vizinho mais próximo entre pontos reais e sintéticos. Aqui essas distâncias são medidas num embedding $\Phi$, e o código compara cinco escolhas de $\Phi$:

- identidade;
- PCA;
- Deep SVDD;
- autoencoder (AE);
- autoencoder com remoção de ruído (DAE).

As comparações usam geradores com defeitos conhecidos, em dois tipos de dados:

- uma mistura gaussiana ($d=2$ e $d=10$);
- o MNIST.

Para cada $\Phi$, o código mede a validade dos testes (nível) e o poder contra cada defeito. Todos os resultados e figuras do artigo saem deste código.

## Organização dos arquivos

| arquivo | conteúdo |
|---|---|
| `conformal_phi.py` | biblioteca: geração dos dados e dos geradores defeituosos, os cinco $\Phi$ (redes em PyTorch), p-valores conformais, bandas de decisão, experimentos e figuras |
| `simulation_conformal_phi.ipynb` | mistura gaussiana com $d=2$ e $d=10$: cenários, validade, poder em função da intensidade do defeito, sonda linear e validade com $\Phi$ retreinado a cada réplica |
| `simulation_conformal_mnist.ipynb` | MNIST: treino dos $\Phi$, sonda linear, embeddings, cenários (perda de modos, translação, cópia com ruído) e validade |
| `figuras_artigo.py` | reúne as figuras do artigo, com os nomes usados no LaTeX, em `saida_simulacao_phi/figuras_artigo/` |
| `executar.sh` | roda os dois notebooks e depois `figuras_artigo.py` |
| `Dockerfile`, `requirements.txt` | ambiente (Python 3.11, PyTorch 2.0.1 para CPU) |

Os notebooks já estão salvos com as saídas da execução usada no artigo.

## Dados

- **Mistura gaussiana:** gerada pelo próprio código, não precisa de download.
- **MNIST:** baixado automaticamente na primeira execução, a partir de `https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz` (11 MB). O arquivo fica em `dados/mnist.npz`. Se já existir uma cópia em `~/.keras/datasets/mnist.npz`, ela é usada no lugar do download.

## Construção da imagem

```bash
docker build -t cpe727-alicecipriano .
```

## Execução

Para reproduzir tudo (os dois notebooks e as figuras), rode a partir desta pasta:

```bash
docker run --rm -v "$(pwd)/dados:/app/dados" -v "$(pwd)/saida_simulacao_phi:/app/saida_simulacao_phi" cpe727-alicecipriano
```

Esse comando executa `executar.sh`. Os notebooks são executados e regravados com as saídas novas, mas isso acontece só dentro do container. Para guardar os notebooks executados na sua máquina, monte a pasta inteira:

```bash
docker run --rm -v "$(pwd):/app" cpe727-alicecipriano
```

Também é possível rodar só uma parte:

```bash
# só a mistura gaussiana
docker run --rm -v "$(pwd)/saida_simulacao_phi:/app/saida_simulacao_phi" cpe727-alicecipriano \
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 simulation_conformal_phi.ipynb

# só o MNIST
docker run --rm -v "$(pwd)/dados:/app/dados" -v "$(pwd)/saida_simulacao_phi:/app/saida_simulacao_phi" cpe727-alicecipriano \
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 simulation_conformal_mnist.ipynb
```

**Teste rápido.** Com `-e QUICK=1`, os notebooks usam menos réplicas (30, 400 e 20, no lugar de 200, 2000 e 100). Isso serve para conferir que tudo roda, mas os números não são os do artigo. Os resultados do modo rápido ficam num cache separado (`saida_simulacao_phi/resultados_quick/`):

```bash
docker run --rm -e QUICK=1 -v "$(pwd)/saida_simulacao_phi:/app/saida_simulacao_phi" cpe727-alicecipriano \
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 simulation_conformal_phi.ipynb
```

**Sem Docker.** Com Python 3.8 ou mais novo e os pacotes de `requirements.txt` instalados, basta abrir os notebooks no Jupyter ou rodar `sh executar.sh`.

**Cache.** O notebook da gaussiana guarda os resultados de cada experimento em `saida_simulacao_phi/resultados/*.pkl` e os reutiliza nas execuções seguintes. Para recalcular do zero, apague essa pasta ou defina `USAR_CACHE = False` na primeira célula.

**Teste de regressão.** A célula de teste de regressão do notebook da gaussiana compara $\Phi=$ identidade com o notebook original do teste conformal. Esse notebook não faz parte desta entrega, então a célula é pulada. A saída salva no notebook mostra o resultado da execução original: os resultados foram idênticos.

## Requisitos de hardware

- Só CPU; não precisa de GPU.
- Cerca de 4 GB de RAM: o MNIST inteiro ocupa cerca de 220 MB em memória.
- Tempo aproximado num notebook comum:
  - mistura gaussiana: cerca de 50 min, dos quais cerca de 35 min são do experimento com $\Phi$ retreinado a cada réplica;
  - MNIST: cerca de 2,7 h;
  - modo rápido (gaussiana): cerca de 6 min.

## Resultados esperados

As saídas ficam em `saida_simulacao_phi/`:

| pasta | conteúdo |
|---|---|
| `d2/`, `d10/` | figuras da mistura gaussiana: curvas por cenário e por $\Phi$, rejeições, validade, poder, embeddings |
| `mnist/` | figuras do MNIST: exemplos dos geradores, treino, embeddings, poder, reconstruções, razões de distâncias, validade |
| `resultados/` | cache dos experimentos da gaussiana (`.pkl`) |
| `figuras_artigo/` | as figuras do artigo, com os nomes usados no LaTeX |

As tabelas impressas nos notebooks devem coincidir com os números do artigo. Por exemplo:

- todos os testes mantêm o nível, com desvio máximo $|\Pr(p\le\varepsilon)-\varepsilon|$ de 0,019 ($d=2$), 0,028 ($d=10$) e 0,017 (MNIST);
- o Deep SVDD rejeita o recall na perda de modos em no máximo 9% das réplicas;
- no MNIST, o DAE reconhece a cópia com ruído até $\sigma=0{,}3$, e o AE já não a reconhece em $\sigma=0{,}2$.

Todas as sementes são fixas (semente principal 2026), mas versões diferentes de PyTorch ou de BLAS podem mudar levemente o treino das redes. Na imagem Docker, o número de épocas de cada rede na gaussiana é o mesmo do artigo.
