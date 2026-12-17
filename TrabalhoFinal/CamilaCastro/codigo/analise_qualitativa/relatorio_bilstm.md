# Análise da BiLSTM — seed 44

## Resultados por bloco
 bloco  noticias  acuracia_pct  f1_macro_pct
     1      2395     90.772443     90.796111
     2      2394     92.105263     92.147926
     3      2394     92.021721     92.101719
     4      2394     92.272348     92.310177
     5      2394     92.439432     92.457106

## Principais confusões
real     prevista
poder    mercado     217
mercado  poder       197
         mundo       149
mundo    mercado      98
         poder        68
poder    mundo        66
mercado  esporte      56
mundo    esporte      40
esporte  mundo        23
         poder        23

## Exemplos para análise qualitativa

### poder → esporte
Trecho: Após derrota, Freixo diz que sua vitória foi ter colocado o povo novamente nas ruas. SÉRGIO RANGEL DO RIO  Apesar da derrota, o deputado estadual Marcelo Freixo

Interpretação: a investigar.

### mundo → esporte
Trecho: Brasil joga copa de futebol americano nos EUA, onde o 'soccer' só cresce. Só nos Estados Unidos o futebol é conhecido como "soccer", corruptela de "association"

Interpretação: a investigar.

### mundo → esporte
Trecho: Três atletas olímpicos franceses morrem em acidente na Argentina. Três atletas olímpicos franceses estão entre os dez mortos no choque entre dois helicópteros n

Interpretação: a investigar.

### poder → mercado
Trecho: Custo da dívida dos Estados cresce duas vezes mais que a inflação. O endividamento dos Estados brasileiros em moeda estrangeira no período de bonança da economi

Interpretação: a investigar.

### poder → esporte
Trecho: Ministério Público vai apurar ação de promotor dentro de jornal de Sorocaba. A Corregedoria do Ministério Público do Estado de São Paulo abriu investigação para

Interpretação: a investigar.

### mercado → esporte
Trecho: Editora da 'Time' anuncia receita abaixo do esperado e cortes de custos. A editora da revista "Time" reportou receita trimestral abaixo do esperado nesta terça-

Interpretação: a investigar.

### esporte → mercado
Trecho: Comprador da cobertura de Teixeira diz que pagou valor de mercado. Comprador da cobertura vendida pelo ex-presidente da CBF Ricardo Teixeira por menos da metade

Interpretação: a investigar.

### mundo → mercado
Trecho: Após enchentes, banco aprova crédito de US$ 50 mi para o Paraguai. O CAF - Banco de Desenvolvimento da América Latina aprovou nesta terça-feira (29) uma doação 

Interpretação: a investigar.

### mercado → poder
Trecho: Cunha se isenta de 'pauta-bomba' e diz que governo perdeu controle da base. Responsável por comandar as maiores derrotas do governo federal na Câmara em 2015, o

Interpretação: a investigar.

### mercado → poder
Trecho: PT vai ao STF para tentar anular sessão que vota lei das terceirizações. A bancada de deputados do PT anunciou que ingressou com um mandado de segurança no Supr

Interpretação: a investigar.

### esporte → mundo
Trecho: Dupla de refugiados troca guerra civil na Síria pelo futebol na Europa. Hamdi Al-Kadri e Mohammed Jaddou saem de casa sem medo da morte na próxima esquina. Isso

Interpretação: a investigar.

### mundo → mercado
Trecho: Preço do petróleo é ameaça ao projeto de poder de Putin na Rússia. "A economia é o maior problema de Putin", afirma George Friedman, da consultoria Geopolitical

Interpretação: a investigar.