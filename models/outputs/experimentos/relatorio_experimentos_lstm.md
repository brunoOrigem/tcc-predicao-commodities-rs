# Relatório — Experimentos com a LSTM (arquitetura, variáveis e previsão direta)

**Protocolo comum a todas as etapas:** previsão dos **30 dias seguintes a 31/01/2026** (01/02 a 02/03/2026) em horizonte fechado, sem nenhum
preço do período de teste. Pipeline idêntico ao de `lstm_<cultura>.ipynb` (LSTM em diferenças, 37 variáveis, `LOOKBACK = 30`,
`MinMaxScaler` ajustado só no treino, Adam 0,001, MSE, 200 épocas, lote 32, `validation_split = 0,1`, `EarlyStopping(patience = 15)`,
previsão recursiva com `atualizar_derivadas`), mudando apenas o que cada etapa pede. Sementes fixadas (`random`, NumPy, TensorFlow)
antes de cada treino, com `enable_op_determinism()`.

**Validação (regra 6):** a configuração atual com a semente 42 reproduziu exatamente o RMSE registrado — arroz 0,3435 e trigo 6,9026
(diferença 0,0%). Por isso a configuração A da Etapa 1 reaproveita as 10 sementes de `metricas_lstm_sementes.csv`.

**Referências** (`metricas_sarima_*.csv`, `metricas_sarimax_*.csv`; ingênuo = último preço do treino repetido por 30 dias):
arroz — SARIMA 0,466, SARIMAX 0,466, ingênuo 0,953 R\$/saca; trigo — SARIMA 19,29, SARIMAX 18,29, ingênuo 20,89 R\$/t.

**Como ler a coluna "desvio da variação diária prevista":** é o desvio-padrão das 30 variações diárias da previsão. Uma reta perfeita tem
desvio 0. Para comparação, o **preço real** no teste tem desvio de **0,122 R\$/saca** (arroz) e **4,51 R\$/t** (trigo).

Scripts: `models/experimentos_lstm.py` (treinos), `models/experimentos_resumo.py` (tabelas e gráficos) e `models/rodar_experimentos.sh` (execução completa).
Saídas: `etapa1_*`, `etapa2_*` e `etapa3_*` em `models/outputs/`.

---

## 1. Tabelas-resumo (Capítulo 7)

### 1.1 Arroz (R\$/saca)

| Etapa | Configuração | Sementes | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | Sementes < SARIMAX |
|---|---|---|---|---|---|---|---|
| 1 | **A — LSTM(64) + Dropout 0,2 (atual)** | 10 | 1,157 ± 0,848 | 1,78% | 0,882 | 0,0126 | 3/10 |
| 1 | B — LSTM(64) + LSTM(32), Dropout 0,2 | 10 | 1,715 ± 0,773 | 2,67% | 1,518 | 0,0052 | 1/10 |
| 1 | C — LSTM(64), sem Dropout | 10 | 2,144 ± 1,680 | 3,37% | 1,494 | 0,0184 | 0/10 |
| 1 | D — LSTM(64) + LSTM(32), sem Dropout | 10 | 1,508 ± 1,128 | 2,35% | 0,255 | 0,0118 | 0/10 |
| 2 | A — variáveis atuais | 5 | 1,361 ± 1,027 | 2,09% | 1,233 | 0,0138 | 1/5 |
| 2 | a — dia da semana | 5 | 1,336 ± 1,284 | 2,06% | 1,306 | 0,0169 | 2/5 |
| 2 | **b — StandardScaler no alvo** | 5 | **0,651 ± 0,453** | 0,98% | 0,522 | 0,0042 | 3/5 |
| 2 | A recortado (sem o 1º ano) | 5 | 1,214 ± 0,419 | 1,87% | 0,229 | 0,0153 | 0/5 |
| 2 | d — sazonais (ano anterior) | 5 | 1,489 ± 0,933 | 2,29% | 0,652 | 0,0192 | 1/5 |
| 2 | Todas (a + b + d) | 5 | 1,132 ± 0,538 | 1,72% | 1,016 | 0,0202 | 1/5 |
| 3 | **Direta (Dense 30) com b** | 10 | **0,607 ± 0,493** | 0,94% | **0,208** | 0,0233 | 6/10 |
| — | *SARIMA* | — | *0,466* | *0,64%* | — | — | — |
| — | *SARIMAX* | — | *0,466* | *0,64%* | — | — | — |
| — | *Ingênuo* | — | *0,953* | *1,46%* | — | — | — |
| — | *Preço real (referência do desvio)* | — | — | — | — | *0,122* | — |

### 1.2 Trigo (R\$/t)

| Etapa | Configuração | Sementes | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | Sementes < SARIMAX |
|---|---|---|---|---|---|---|---|
| 1 | **A — LSTM(64) + Dropout 0,2 (atual)** | 10 | 20,73 ± 11,25 | 1,51% | 20,41 | 0,165 | 4/10 |
| 1 | **B — LSTM(64) + LSTM(32), Dropout 0,2** | 10 | **16,35 ± 5,86** | 1,18% | 16,06 | 0,120 | **6/10** |
| 1 | C — LSTM(64), sem Dropout | 10 | 50,59 ± 29,39 | 3,98% | 50,46 | 0,390 | 1/10 |
| 1 | D — LSTM(64) + LSTM(32), sem Dropout | 10 | 37,04 ± 26,29 | 2,87% | 34,85 | 0,248 | 2/10 |
| 2 | A — variáveis atuais | 5 | 16,35 ± 6,63 | 1,15% | 16,08 | 0,194 | 3/5 |
| 2 | a — dia da semana | 5 | 20,31 ± 5,22 | 1,46% | 20,24 | 0,229 | 2/5 |
| 2 | b — StandardScaler no alvo | 5 | 20,43 ± 3,76 | 1,48% | 20,40 | 0,119 | 2/5 |
| 2 | **c — paridade (lag 7 e 14)** | 5 | **14,98 ± 6,43** | 1,07% | **14,54** | 0,231 | 3/5 |
| 2 | A recortado (sem o 1º ano) | 5 | 19,61 ± 5,48 | 1,41% | 19,51 | 0,190 | 3/5 |
| 2 | d — sazonais (ano anterior) | 5 | 19,91 ± 6,22 | 1,43% | 19,79 | 0,360 | 2/5 |
| 2 | Todas (a + b + c + d) | 5 | 26,45 ± 6,90 | 1,99% | 26,40 | 0,369 | 1/5 |
| 3 | Direta (Dense 30) com c | 10 | 27,04 ± 5,74 | 2,00% | 26,99 | 0,461 | 1/10 |
| — | *SARIMA* | — | *19,29* | *1,35%* | — | — | — |
| — | *SARIMAX* | — | *18,29* | *1,30%* | — | — | — |
| — | *Ingênuo* | — | *20,89* | *1,49%* | — | — | — |
| — | *Preço real (referência do desvio)* | — | — | — | — | *4,51* | — |

Na Etapa 2, a linha "A — variáveis atuais" usa as mesmas 5 sementes (42, 1, 2, 3, 4) das demais configurações, para comparação justa.
"A recortado" é a referência das configurações que exigem o período recortado (d e todas). Tabelas completas, com MAE, inclinação, épocas e
sementes < ingênuo: `etapa<N>_resumo.csv` e `etapa<N>_tabelas.md`.

---

## 2. Interpretação por etapa

**Etapa 1 — arquitetura.** Nenhuma arquitetura fez a LSTM bater o SARIMAX de forma consistente nas duas culturas. **Remover o Dropout
piorou muito** (C e D): o erro e a dispersão entre sementes aumentaram nas duas culturas (trigo C: 50,6 ± 29,4), mostrando que a
regularização é necessária. **A rede empilhada com Dropout (B)** teve resultado oposto nas culturas: no **trigo** foi a melhor configuração
da etapa, com média abaixo do SARIMAX (16,35 contra 18,29), **6 de 10 sementes melhores que o SARIMAX** e o desvio entre sementes caindo à metade
(5,86 contra 11,25); no **arroz** piorou (1,72 contra 1,16), com 1 de 10 sementes abaixo do SARIMAX. As previsões continuam praticamente retas:
o desvio da variação diária prevista é 7 a 40 vezes menor que o do preço real (B tem o menor desvio, ou seja, a reta mais "pura").
O ensemble de D no arroz (0,255) parece ótimo, mas nenhuma semente de D bate o SARIMAX: o bom ensemble vem do cancelamento entre
sementes que sobem e sementes que descem, não de previsões individuais boas.

**Etapa 2 — variáveis.** Duas mudanças isoladas ajudaram, cada uma em uma cultura: no **arroz**, o **StandardScaler no alvo (b)** reduziu o RMSE médio
de 1,36 para 0,65 e o desvio entre sementes de 1,03 para 0,45, mas a média continua acima do SARIMAX (0,47) e só 3 de 5 sementes o superam;
no **trigo**, a **paridade de importação defasada (c)** reduziu a média de 16,35 para 14,98 (abaixo do SARIMAX, 3 de 5 sementes melhores),
coerente com o resultado do SARIMAX do trigo. As **demais variáveis não ajudaram**: dia da semana (a) e as sazonais (d) pioraram ou ficaram
iguais ao respectivo controle, e **juntar todas** foi pior do que a melhor isolada nas duas culturas (no trigo, o pior resultado da etapa,
26,45). O dia da semana e as sazonais aumentaram um pouco o desvio da variação diária prevista (de 0,014 para 0,017–0,020 no arroz; de 0,19
para 0,23–0,37 no trigo), mas sem produzir degraus visíveis nos fins de semana nem curvatura sazonal relevante: **a previsão continua quase uma reta.**
O recorte do primeiro ano, sozinho, piorou o trigo (19,61 contra 16,35) e manteve o arroz (1,21 contra 1,36), o que indica sensibilidade da
rede ao período de treino.

**Etapa 3 — previsão direta.** O resultado se divide entre as culturas. No **arroz**, a previsão direta (Dense 30 com o StandardScaler) foi a
melhor LSTM de todos os experimentos: média de 0,607 ± 0,493, **6 de 10 sementes abaixo do SARIMAX** (a semente 42 empata, 0,4650 contra 0,4655)
e **ensemble com RMSE de 0,208, menos da metade do SARIMAX**; além disso, **todas as 10 sementes projetam alta** (inclinação de +0,004 a +0,149
R\$/saca por dia, contra +0,048 real), enquanto a recursiva mudava de sinal entre sementes. No **trigo**, a direta foi pior que a recursiva
(27,04 contra 14,98), com 8 de 10 sementes projetando queda enquanto o preço subiu. A direta é a forma que mais "dobra" a reta (maior desvio da
variação diária prevista nas duas culturas), mas ainda muito longe da variação real.

**A variação entre sementes diminuiu?** Sim, em parte: no trigo, B (5,86) e b (3,76) reduziram o desvio do RMSE em relação a A (11,25 e 6,63);
no arroz, b (0,45) e o recorte (0,42) reduziram em relação a A (1,03). A previsão direta do arroz eliminou a troca de sinal da inclinação.
Mas as configurações sem Dropout aumentaram muito a variação.

---

## 3. Como cada variável nova respeita a ausência de vazamento (regra 7)

| Variável | Construção | Na recursão (01/02 a 02/03) |
|---|---|---|
| `dow_sin`, `dow_cos`, `fim_semana` | Calculadas só a partir da data (dia da semana) | Determinísticas: conhecidas de antemão, não usam preço. |
| StandardScaler do alvo | `fit` só nas variações do treino (até 31/01/2026) | Apenas desfaz a escala das previsões. |
| `paridade_lag_7`, `paridade_lag_14` | CBOT × dólar, alinhados por data com *forward fill* e `shift(k)`, exatamente como no `sarimax_trigo.ipynb` | Não usam o preço do trigo. Nos primeiros 7 (lag 7) e 14 (lag 14) dias do teste já eram conhecidas em 31/01; nos demais dias usam a paridade **observada**, assim como o SARIMAX usa a exógena observada e como o `dolar_venda` já fazia na LSTM. É uma exógena de mercado, não informação do alvo. |
| `delta_sazonal` | Média da variação diária por dia do ano calculada **só com o treino**, suavizada (média móvel centrada de 15 dias, circular) | Fixa: o perfil não usa nenhum dado do teste. *Ressalva:* dentro do treino, o perfil de cada dia inclui variações de outros anos do próprio treino (estatística *in-sample*), o que pode favorecer o ajuste, mas não vaza informação do teste. |
| `var_ano_anterior` | `preco.shift(365) / preco.shift(395) − 1` | Fixa: no teste usa preços de fev–mar/2025 (≥ 365 dias antes), conhecidos em 31/01/2026. |
| `preco_vs_ano_anterior` | `preco.shift(1) / preco.shift(365) − 1` | **Recalculada** em `atualizar_derivadas` a cada passo com o preço **previsto** da véspera. |
| Previsão direta (Etapa 3) | Janela de 02/01 a 31/01/2026 → 30 variações | Nenhuma recursão: só entram valores conhecidos até 31/01/2026. As amostras de treino usam apenas janelas cujos 30 alvos estão dentro do treino. |

---

## 4. Recomendação: o que reportar

1. **Modelo de referência do trabalho: SARIMAX.** Nenhuma configuração da LSTM o superou de forma consistente **nas duas culturas**, e a avaliação
   com várias origens (`rolling_origin.ipynb`) já mostrava o SARIMAX como o mais estável.
2. **LSTM oficial: manter a configuração A** (`metricas_lstm_<cultura>.csv`, média de 10 sementes), que foi especificada **antes** de olhar o teste.
   As melhores variantes encontradas aqui — **B no trigo** (16,35 ± 5,86; 6/10 sementes < SARIMAX) e a **previsão direta com StandardScaler no arroz**
   (0,607 ± 0,493; ensemble 0,208) — foram **escolhidas pelo desempenho no mesmo período de teste** em que são avaliadas. Isso torna seus números
   otimistas (viés de seleção), sobretudo porque a melhor variante é diferente em cada cultura. Elas devem aparecer no Capítulo 7 como **resultado
   exploratório promissor**, não como o modelo final.
3. **O que as tabelas sustentam:** (i) o Dropout é necessário; (ii) a paridade defasada ajuda a LSTM do trigo, como ajudou o SARIMAX; (iii) a escala
   do alvo importa no arroz; (iv) variáveis de calendário e sazonais não tiraram a previsão do formato de reta; (v) nenhuma mudança testada fez a
   LSTM capturar a variação diária do preço.
4. **Trabalho futuro:** validar B (trigo) e a previsão direta (arroz) com várias origens de previsão, como no `rolling_origin.ipynb`, antes de
   afirmar que são melhores que o SARIMAX.

---

## 5. Observações de execução

- A Etapa 1 rodou com 4 configurações × 10 sementes × 2 culturas (60 treinos novos + 20 reaproveitados); a Etapa 2, com 5 sementes (55 treinos);
  a Etapa 3, com 10 sementes (20 treinos). Arroz e trigo rodaram em processos paralelos (máquina com 16 núcleos).
- Por falta de memória, o processo que coordenava as etapas foi encerrado e, na retomada, duas cópias do coordenador rodaram ao mesmo tempo:
  as 55 combinações da Etapa 2 foram treinadas duas vezes, com **resultados idênticos** (diferença 0,0, graças ao determinismo); as linhas
  repetidas foram removidas, e o código passou a ignorar duplicatas. A Etapa 3 iniciada nessa situação usou a configuração errada (A) e foi
  descartada e refeita com a configuração correta (b no arroz, c no trigo).
- A escolha da configuração da Etapa 3 seguiu a regra pedida (menor RMSE médio nas 5 sementes da Etapa 2): arroz — b (0,651); trigo — c (14,98).

---

## 6. Erro por horizonte (avaliação em 6 origens)

Calculado por `models/experimentos/erro_por_horizonte.py` a partir das previsões do *rolling origin* (sem retreinar): RMSE dos dias 1 a *h*
de cada origem (LSTM = média de 5 sementes por origem), em média nas 6 origens; desvio entre origens entre parênteses. Os valores de 30 dias
reproduzem `rolling_origin/resumo_rolling_origin.csv`. Arquivos: `rolling_origin/metricas_por_horizonte.csv` (inclui também o RMSE relativo ao
ingênuo, com média e desvio entre as origens) e `rolling_origin/erro_por_horizonte.png`.

> **Número de sementes da LSTM.** O teste oficial de 30 dias (01/02 a 02/03/2026, `lstm_sementes.ipynb`) usa a média de **10 sementes**
> (42 e 1 a 9), assim como as Etapas 1 e 3 deste relatório. O *rolling origin* (`rolling_origin.py`) e a Etapa 2 usam **5 sementes**
> (42 e 1 a 4), por restrição de tempo de processamento. Por isso, na origem de 31/01/2026, a LSTM do *rolling origin* (média de 5 sementes)
> não coincide com a métrica oficial (média de 10).

**Arroz** (R\$/saca)

| Modelo | Até 7 dias | Até 15 dias | Até 30 dias |
|---|---|---|---|
| SARIMA | 0,33 (0,22) | 0,73 (0,60) | 1,25 (0,79) |
| SARIMAX | 0,33 (0,22) | 0,73 (0,60) | 1,24 (0,79) |
| LSTM (média de 5 sementes) | 0,90 (0,59) | 1,83 (1,49) | 3,10 (2,39) |
| Ingênuo | 0,55 (0,44) | 1,06 (1,02) | 1,63 (1,31) |
| *Origens em que a LSTM bateu o SARIMAX* | 0 de 6 | 1 de 6 | 2 de 6 |
| *Origens em que o SARIMAX bateu o Ingênuo* | 5 de 6 | 4 de 6 | 3 de 6 |
| *Origens em que a LSTM bateu o Ingênuo* | 0 de 6 | 1 de 6 | 1 de 6 |

**Trigo** (R\$/t)

| Modelo | Até 7 dias | Até 15 dias | Até 30 dias |
|---|---|---|---|
| SARIMA | 9,52 (6,72) | 15,82 (16,36) | 26,54 (30,77) |
| SARIMAX | 9,94 (6,76) | 15,94 (16,25) | 25,74 (30,96) |
| LSTM (média de 5 sementes) | 9,44 (4,52) | 14,81 (9,14) | 25,67 (16,15) |
| Ingênuo | 9,98 (8,16) | 18,07 (17,71) | 29,88 (32,25) |
| *Origens em que a LSTM bateu o SARIMAX* | 3 de 6 | 3 de 6 | 3 de 6 |
| *Origens em que o SARIMAX bateu o Ingênuo* | 3 de 6 | 5 de 6 | 5 de 6 |
| *Origens em que a LSTM bateu o Ingênuo* | 3 de 6 | 3 de 6 | 3 de 6 |

**Interpretação.** No **arroz**, a ordem dos modelos é a mesma em todos os horizontes: SARIMA e SARIMAX (praticamente idênticos) são os
melhores, o ingênuo vem em seguida e a LSTM é a pior — já na primeira semana ela erra quase três vezes mais que o SARIMAX (0,90 contra 0,33) e
não o supera em nenhuma origem; a vantagem dos modelos estatísticos sobre o ingênuo é maior no curto prazo (5 de 6 origens até 7 dias) e se
reduz até 30 dias (3 de 6). No **trigo**, os quatro modelos ficam muito próximos na primeira semana (9,4 a 10,0 R\$/t), e o ganho sobre o
ingênuo aparece a partir de 15 dias. A LSTM tem o menor RMSE médio e a menor dispersão **absoluta** do RMSE entre as origens (desvio de 4,52,
9,14 e 16,15 R\$/t em 7, 15 e 30 dias), mas o desempenho **relativo** ao ingênuo mais irregular: o desvio do RMSE relativo entre as origens é
de 0,77, 0,54 e 0,89 na LSTM, contra 0,43, 0,13 e 0,28 no SARIMAX (em 30 dias, 0,89 contra 0,28, como em `resumo_rolling_origin.csv`), e a
média desse RMSE relativo fica acima de 1 em todos os horizontes na LSTM (1,32, 1,08 e 1,26) e abaixo de 1 no SARIMAX a partir de 15 dias
(0,90 e 0,84). A menor dispersão absoluta vem de a LSTM errar menos na origem de outubro/2025, de queda forte, que domina os valores em R\$/t.
Como a LSTM supera o SARIMAX em apenas 3 das 6 origens, a conclusão é de **empate**, sem vantagem consistente. O resultado confirma a conclusão da avaliação em
várias origens: o SARIMAX é o modelo mais confiável nas duas culturas, e a LSTM só é competitiva no trigo.
