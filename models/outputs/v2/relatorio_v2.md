# Relatório v2 — LSTM direta (MIMO) com ensemble contra SARIMA, SARIMAX e ETS

**Protocolo comum a todos os modelos**

- **Backtest de 2025:** modelos ajustados só até **31/01/2025**; 48 origens semanais de **01/02/2025 a 27/12/2025** (a cada 7 dias até
  01/01/2026); em cada origem, previsão dos 30 dias seguintes usando apenas informações conhecidas até a origem.
- **Previsão oficial:** modelos ajustados até **31/01/2026** e previsão de **01/02 a 02/03/2026**.
- **Métricas** (as mesmas da orientadora): RMSE sobre todas as previsões (48 origens × 30 horizontes), MAE, MAPE, RMSE médio por origem e
  percentual de origens com RMSE menor que o ingênuo.

**Modelos**

| Modelo | Como prevê no backtest |
|---|---|
| **LSTM v2 (ensemble)** | `lstm_<cultura>_v2.ipynb`: LSTM(32) + Dropout 0,3 + Dense(30) (previsão direta MIMO das 30 variações acumuladas), perda Huber, L2, janela de 60 dias, ensemble de 10 sementes (0 a 9), treinada uma vez até 31/01/2025. Arroz: 11 atributos estacionários; trigo: os mesmos 11 + `paridade_ret_7` e `paridade_ret_30`. |
| **SARIMA(1,1,1)(1,0,1)[7]** | `backtest_estatisticos_v2.py`: parâmetros estimados até 31/01/2025 e aplicados à série até cada origem com `res.apply` (sem reestimar), como a LSTM. |
| **SARIMAX** | Mesma ordem e forma de ajuste, com a exógena **defasada em 30 dias**, para que todo o horizonte seja conhecido na origem: arroz = chuva (média das praças); trigo = paridade CBOT × dólar. |
| **ETS amortecido, tendência de 30 dias, ingênuo** | Baselines do notebook da orientadora, recalculados em cada origem. |

**Conferência com os valores de referência:** todos os baselines e o SARIMA bateram exatamente (arroz: SARIMA 2,65, ETS 2,78, tendência 3,22,
ingênuo 3,68; trigo: SARIMA 40,25, ETS 40,40, ingênuo 43,20; fev/2026 arroz: ETS 0,49, ingênuo 0,95). A LSTM ensemble do arroz deu 2,53 no
backtest (referência 2,54, diferença de 0,4%) e 1,66 em fev/2026 (igual à referência).

---

## 1. Backtest de 2025 (48 origens × 30 dias)

### Arroz (R\$/saca)

| Modelo | RMSE | MAE | MAPE | RMSE médio por origem | Origens melhores que o ingênuo |
|---|---|---|---|---|---|
| **LSTM v2 ensemble (10 sementes)** | **2,53** | 1,78 | 2,57% | 2,11 | 62% |
| SARIMA | 2,65 | **1,72** | **2,45%** | **2,04** | 69% |
| SARIMAX (chuva com 30 dias de atraso) | 2,65 | 1,72 | 2,45% | 2,04 | 69% |
| ETS amortecido | 2,78 | 1,82 | 2,57% | 2,15 | **71%** |
| Tendência 30 dias | 3,22 | 2,20 | 3,10% | 2,59 | 58% |
| Ingênuo | 3,68 | 2,45 | 3,49% | 2,82 | — |

### Trigo (R\$/t)

| Modelo | RMSE | MAE | MAPE | RMSE médio por origem | Origens melhores que o ingênuo |
|---|---|---|---|---|---|
| **LSTM v2 ensemble (10 sementes)** | **33,49** | **22,04** | **1,73%** | **26,17** | 69% |
| SARIMA | 40,25 | 26,05 | 2,08% | 31,09 | **83%** |
| SARIMAX (paridade com 30 dias de atraso) | 40,26 | 26,05 | 2,08% | 31,08 | **83%** |
| ETS amortecido | 40,40 | 26,25 | 2,11% | 31,27 | 65% |
| Tendência 30 dias | 42,67 | 29,77 | 2,35% | 35,33 | 54% |
| Ingênuo | 43,20 | 29,04 | 2,32% | 34,34 | — |

## 2. RMSE por horizonte no backtest (todas as origens, dias 1 a h)

| Modelo | Arroz até 7 d | até 15 d | até 30 d | Trigo até 7 d | até 15 d | até 30 d |
|---|---|---|---|---|---|---|
| LSTM v2 ensemble (10 sementes) | 0,80 | **1,33** | **2,53** | **13,67** | **20,58** | **33,49** |
| SARIMA | **0,74** | 1,35 | 2,65 | 14,55 | 23,28 | 40,25 |
| SARIMAX (exógena com 30 dias de atraso) | **0,74** | 1,35 | 2,65 | 14,54 | 23,28 | 40,26 |
| ETS amortecido | 0,80 | 1,43 | 2,78 | 14,70 | 23,36 | 40,40 |
| Tendência 30 dias | 0,88 | 1,63 | 3,22 | 14,41 | 23,42 | 42,67 |
| Ingênuo | 1,17 | 2,06 | 3,68 | 15,55 | 25,25 | 43,20 |

No gráfico do arroz (`v2_arroz.png`), a curva do SARIMA fica por baixo da do SARIMAX: as duas coincidem.

## 3. Teste de Diebold-Mariano (LSTM v2 ensemble contra cada modelo)

Perda = erro quadrático médio dos 30 dias em cada origem (n = 48). Variância de longo prazo de Newey-West (núcleo de Bartlett, 4 defasagens,
porque origens semanais com horizonte de 30 dias se sobrepõem por até 4 semanas) e correção de Harvey, Leybourne e Newbold (1997) com h = 5;
p-valor bilateral pela t de Student com 47 graus de liberdade. Diferença negativa = a LSTM tem perda menor.

| Cultura | Comparação | Diferença média de perda | DM (Harvey) | p-valor | Menor perda | Conclusão a 5% |
|---|---|---|---|---|---|---|
| Arroz | LSTM × SARIMA | −0,64 | −0,62 | 0,537 | LSTM | sem diferença significativa |
| Arroz | LSTM × SARIMAX | −0,64 | −0,62 | 0,537 | LSTM | sem diferença significativa |
| Arroz | LSTM × ETS amortecido | −1,33 | −0,93 | 0,357 | LSTM | sem diferença significativa |
| Arroz | LSTM × tendência 30 dias | −3,96 | −1,84 | 0,073 | LSTM | sem diferença significativa |
| Arroz | LSTM × ingênuo | −7,14 | −1,54 | 0,131 | LSTM | sem diferença significativa |
| Trigo | LSTM × SARIMA | −498,46 | −1,54 | 0,131 | LSTM | sem diferença significativa |
| Trigo | LSTM × SARIMAX | −499,62 | −1,54 | 0,130 | LSTM | sem diferença significativa |
| Trigo | LSTM × ETS amortecido | −511,11 | −1,56 | 0,124 | LSTM | sem diferença significativa |
| Trigo | LSTM × tendência 30 dias | −699,21 | −1,89 | 0,064 | LSTM | sem diferença significativa |
| Trigo | LSTM × ingênuo | −745,10 | −1,80 | 0,079 | LSTM | sem diferença significativa |

## 4. Previsão oficial: 01/02 a 02/03/2026

| Modelo | Arroz RMSE | MAE | MAPE | Trigo RMSE | MAE | MAPE |
|---|---|---|---|---|---|---|
| LSTM v2 ensemble (10 sementes) | 1,66 | 1,33 | 2,42% | 15,16 | 11,26 | 1,04% |
| SARIMA | **0,47** | **0,35** | **0,64%** | 19,29 | 14,68 | 1,35% |
| SARIMAX (exógena com 30 dias de atraso) | **0,47** | **0,35** | **0,64%** | 19,29 | 14,69 | 1,35% |
| ETS amortecido | 0,49 | 0,38 | 0,68% | 17,30 | 12,95 | 1,19% |
| Tendência 30 dias | 0,63 | 0,52 | 0,94% | **13,90** | **9,94** | **0,91%** |
| Ingênuo | 0,95 | 0,80 | 1,46% | 20,89 | 16,22 | 1,49% |

Intervalo empírico de 80% da LSTM, calculado a partir dos erros das 48 origens do backtest de 2025 em cada horizonte h:

| Versão | Cálculo | Arroz: cobertura | Arroz: faixa em h = 30 | Trigo: cobertura | Trigo: faixa em h = 30 |
|---|---|---|---|---|---|
| Original | quantis de 10% e 90% do erro com sinal | 10% | 48,48 – 53,51 | 100% | 1.003,08 – 1.111,54 |
| **Simétrica (adotada)** | previsto × exp(± q_h), q_h = quantil de 80% de \|ln(real / previsto)\| | **100%** | 49,06 – 56,22 | **100%** | 1.009,55 – 1.131,07 |

A versão original herdava o viés de queda da LSTM do arroz no backtest de 2025: os quantis do erro com sinal deslocavam o intervalo para
baixo, e o preço de fevereiro/2026, que subiu, ficou acima do limite superior em 27 dos 30 dias. A versão simétrica (`intervalo_simetrico_v2.py`)
usa só a magnitude do erro, centra o intervalo na previsão e o alarga (em h = 30, de 5,02 para 7,17 R\$/saca no arroz e de 108,5 para
121,5 R\$/t no trigo). A previsão do ensemble e todas as métricas de erro não mudam. **Ressalva:** a troca foi decidida depois de ver a
cobertura de fevereiro/2026, portanto é um ajuste *a posteriori* do método do intervalo, e a cobertura de 100% não serve como validação dele.
Nenhum dado posterior a 31/01/2026 entra no cálculo.
O SARIMAX com a exógena **observada** (versão antiga, `metricas_sarimax_trigo.csv`: 18,29 no trigo) usava valores do período de teste; com a
exógena conhecida na origem (30 dias de atraso), o SARIMAX fica igual ao SARIMA nas duas culturas.

## 5. Dispersão entre sementes (RMSE de cada semente sozinha) contra o ensemble

| Cultura | Avaliação | Sementes: média ± desvio | Mín – máx | Ensemble |
|---|---|---|---|---|
| Arroz | Backtest 2025 | 2,60 ± 0,29 | 2,33 – 3,39 | **2,53** |
| Arroz | Fev/2026 | 1,67 ± 0,34 | 1,31 – 2,39 | **1,66** |
| Trigo | Backtest 2025 | 34,14 ± 0,83 | 32,74 – 35,40 | **33,49** |
| Trigo | Fev/2026 | 15,78 ± 8,05 | 8,78 – 35,60 | **15,16** |

Na versão anterior (LSTM recursiva com alvo em diferenças, mesma janela de fev/2026), o RMSE das sementes era 1,16 ± 0,85 (arroz) e
20,73 ± 11,25 (trigo).

## 6. Tempo de execução

| Etapa | Tempo |
|---|---|
| 1. `lstm_arroz_v2.ipynb` (2 cortes × 10 sementes × validação + retreino, backtest e previsão oficial) | 6 min 12 s |
| 2. `backtest_estatisticos_v2.py` (SARIMA e SARIMAX, 2 culturas, 48 origens + previsão oficial) | 1 min 28 s |
| 3. `lstm_trigo_v2.ipynb` | 5 min 8 s |
| 4–5. `comparacao_v2.py` (métricas, Diebold-Mariano, horizontes, gráficos) | 5 s |

## 7. Interpretação

**Arroz.** No backtest de 2025, a LSTM v2 tem o menor RMSE sobre todas as previsões (2,53 contra 2,65 do SARIMA e 2,78 do ETS), mas a vantagem
é pequena e não se confirma por outros critérios: o SARIMA tem MAE, MAPE e RMSE médio por origem menores e vence o ingênuo em mais origens
(69% contra 62%); por horizonte, o SARIMA é melhor na primeira semana (0,74 contra 0,80), os dois empatam em 15 dias e a LSTM só fica à frente no fim do horizonte. O teste de Diebold-Mariano
não encontra diferença significativa da LSTM para nenhum modelo (p de 0,07 a 0,54), nem para o ingênuo. Na previsão oficial de fevereiro/2026,
a LSTM projetou queda enquanto o preço subiu e foi o pior modelo (1,66 contra 0,47 do SARIMA), fora do intervalo de 80% original em 27 dos 30 dias (o intervalo simétrico, adotado depois, cobre todos; ver seção 4).
O ensemble resolveu a instabilidade entre sementes (desvio de 0,29 no backtest), mas, no arroz, a LSTM v2 é **equivalente** aos modelos
estatísticos, não superior.

**Trigo.** A LSTM v2 com a paridade de importação é o melhor modelo em todas as métricas de erro do backtest (RMSE 33,49 contra 40,25 do SARIMA,
−17%; MAE e RMSE médio por origem também menores) e em todos os horizontes, com a diferença crescendo depois de 15 dias. Ainda assim, o SARIMA
vence o ingênuo em mais origens (83% contra 69%), o que indica que o ganho da LSTM vem de errar muito menos em algumas origens, e não de acertar
mais vezes. O Diebold-Mariano aponta perda menor da LSTM contra todos os modelos, mas sem significância a 5% (p = 0,13 contra SARIMA e SARIMAX;
0,06 a 0,08 contra tendência e ingênuo): com 48 origens sobrepostas, a evidência é **sugestiva, não conclusiva**. Em fevereiro/2026, a LSTM
(15,16) superou SARIMA (19,29) e ETS (17,30), mas não a tendência de 30 dias (13,90). Nas duas culturas, a SARIMAX com exógena defasada em
30 dias não acrescentou nada ao SARIMA.

**Ressalvas.** (1) O backtest cobre um único ano (2025); o opcional de 2024 testa se o resultado se mantém. (2) A validação escolheu de 1 a 15
épocas (de 1 a 7 no trigo): como a saída da rede começa no ingênuo, o modelo final fica próximo dele e o ganho vem de ajustes pequenos e
sistemáticos. (3) No arroz, o otimizador do SARIMAX no corte de 31/01/2025 sinalizou não convergência mesmo com 1.000 iterações, mas terminou
na mesma verossimilhança e nos mesmos parâmetros, com RMSE idêntico (2,6503).

**Sem vazamento.** Atributos da LSTM: retornos, médias e volatilidades calculados só com valores até t; normalização e desvio do alvo ajustados
só nas origens de treino, cujo horizonte inteiro termina até o corte; validação com intervalo de 30 dias. Paridade: CBOT e dólar alinhados
por data com *forward fill* (só valores passados). SARIMA/SARIMAX: parâmetros do corte e filtragem só até a origem; exógena defasada em 30 dias.
Intervalo de 80% da previsão oficial: quantis do erro absoluto em log do backtest de 2025, cujas datas terminam em 31/01/2026.

---

**Arquivos (models/outputs/v2/):** `backtest_<cultura>.csv` e `backtest_estatisticos_<cultura>.csv` (previsões do backtest, inclusive cada
semente), `oficial_<cultura>.csv` e `oficial_estatisticos_<cultura>.csv` (fev/2026), `metricas_backtest_v2.csv`, `metricas_horizonte_v2.csv`,
`diebold_mariano_v2.csv`, `metricas_fev2026_v2.csv`, `dispersao_sementes_v2.csv`, `v2_arroz.png`, `v2_trigo.png` e as saídas originais dos
notebooks (`lstm2_*`, `metricas_lstm2_*`, `previsoes_lstm2_*`).

---

## 8. Opcional — backtest de 2024 (modelo treinado até 31/01/2024)

Mesmo protocolo, modelos e hiperparâmetros, com o corte em **31/01/2024** e 48 origens semanais de **01/02/2024 a 26/12/2024**
(`backtest_2024_v2.py`; saídas em `bt2024/`). 2024 inclui as enchentes no RS (maio), um choque de preços diferente da queda de 2025.

| Modelo | Arroz RMSE | RMSE médio por origem | Origens < ingênuo | Trigo RMSE | RMSE médio por origem | Origens < ingênuo |
|---|---|---|---|---|---|---|
| **LSTM v2 ensemble (10 sementes)** | **4,35** | **3,30** | 56% | **30,11** | **26,73** | 56% |
| SARIMA | 4,83 | 3,58 | 60% | 39,37 | 32,87 | 52% |
| SARIMAX (exógena com 30 dias de atraso) | 4,83 | 3,58 | 60% | 39,36 | 32,86 | 52% |
| ETS amortecido | 5,05 | 3,84 | 60% | 37,72 | 32,69 | 54% |
| Tendência 30 dias | 6,03 | 4,74 | 48% | 41,40 | 35,99 | 38% |
| Ingênuo | 5,14 | 3,86 | — | 41,09 | 33,93 | — |

| Modelo | Arroz até 7 d | até 15 d | até 30 d | Trigo até 7 d | até 15 d | até 30 d |
|---|---|---|---|---|---|---|
| LSTM v2 ensemble (10 sementes) | **1,42** | **2,56** | **4,35** | **20,62** | **23,63** | **30,11** |
| SARIMA | 1,55 | 2,85 | 4,83 | 21,37 | 26,46 | 39,37 |
| ETS amortecido | 1,54 | 2,87 | 5,05 | 20,95 | 25,65 | 37,72 |
| Ingênuo | 1,66 | 3,09 | 5,14 | 21,30 | 26,97 | 41,09 |

Diebold-Mariano (LSTM contra cada modelo, mesma especificação da seção 3): a LSTM tem perda média menor em todas as comparações, mas só é
significativa a 5% contra o **ETS no trigo** (p = 0,027). Contra o SARIMA, p = 0,158 (arroz) e 0,068 (trigo); contra o ingênuo, p = 0,270
(arroz) e 0,089 (trigo). Arquivos: `bt2024/metricas_backtest_2024.csv`, `metricas_horizonte_2024.csv`, `diebold_mariano_2024.csv` e
`bt2024_rmse_horizonte.png`. Tempo: LSTM arroz 2,8 min, LSTM trigo 2,3 min, SARIMA/SARIMAX 0,5 min.

**Leitura.** O resultado de 2025 **se mantém em 2024**: a LSTM v2 tem o menor RMSE nas duas culturas e em todos os horizontes, com vantagem
maior no trigo (−24% contra o SARIMA, contra −17% em 2025) do que no arroz (−10%, contra −5%). Como em 2025, a vantagem vem de erros menores
nas origens difíceis, não de vencer mais vezes (a LSTM supera o ingênuo em 56% das origens, perto do SARIMA), e a significância estatística
continua fraca com 48 origens sobrepostas. A conclusão mais defensável para a monografia é: **a LSTM v2 é consistentemente a de menor erro
médio nos dois anos e nas duas culturas, com evidência estatística sugestiva no trigo (p entre 0,03 e 0,13 contra os estatísticos nos dois anos), mas não
conclusiva a 5%; no arroz, a evidência é fraca (p entre 0,10 e 0,16 em 2024 e entre 0,36 e 0,54 em 2025), e ela deve ser tratada como equivalente ao SARIMA.**
