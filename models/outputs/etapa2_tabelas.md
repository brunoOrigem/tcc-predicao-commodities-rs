## Etapa 2 — Novas variáveis de entrada (configuração A, 5 sementes)


### Arroz (R\$/saca)

| Configuração | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | Sementes < SARIMAX | Sementes < ingênuo |
|---|---|---|---|---|---|---|
| A — variáveis atuais (5 sementes) | 1,361 ± 1,027 | 2,09% | 1,233 | 0,0138 | 1/5 | 2/5 |
| a — dia da semana | 1,336 ± 1,284 | 2,06% | 1,306 | 0,0169 | 2/5 | 3/5 |
| b — StandardScaler no alvo | 0,651 ± 0,453 | 0,98% | 0,522 | 0,0042 | 3/5 | 4/5 |
| A recortado — variáveis atuais, período sem o 1º ano | 1,214 ± 0,419 | 1,87% | 0,229 | 0,0153 | 0/5 | 2/5 |
| d — sazonais (ano anterior) | 1,489 ± 0,933 | 2,29% | 0,652 | 0,0192 | 1/5 | 2/5 |
| Todas as variáveis novas | 1,132 ± 0,538 | 1,72% | 1,016 | 0,0202 | 1/5 | 2/5 |
| *SARIMA (referência)* | 0,466 | 0,64% | — | — | — | — |
| *SARIMAX (referência)* | 0,466 | 0,64% | — | — | — | — |
| *Ingênuo (referência)* | 0,953 | 1,46% | — | — | — | — |

### Trigo (R\$/t)

| Configuração | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | Sementes < SARIMAX | Sementes < ingênuo |
|---|---|---|---|---|---|---|
| A — variáveis atuais (5 sementes) | 16,35 ± 6,63 | 1,15% | 16,08 | 0,1939 | 3/5 | 3/5 |
| a — dia da semana | 20,31 ± 5,22 | 1,46% | 20,24 | 0,2289 | 2/5 | 3/5 |
| b — StandardScaler no alvo | 20,43 ± 3,76 | 1,48% | 20,40 | 0,1190 | 2/5 | 2/5 |
| c — paridade (lag 7 e 14) | 14,98 ± 6,43 | 1,07% | 14,54 | 0,2307 | 3/5 | 4/5 |
| A recortado — variáveis atuais, período sem o 1º ano | 19,61 ± 5,48 | 1,41% | 19,51 | 0,1905 | 3/5 | 4/5 |
| d — sazonais (ano anterior) | 19,91 ± 6,22 | 1,43% | 19,79 | 0,3605 | 2/5 | 4/5 |
| Todas as variáveis novas | 26,45 ± 6,90 | 1,99% | 26,40 | 0,3693 | 1/5 | 1/5 |
| *SARIMA (referência)* | 19,29 | 1,35% | — | — | — | — |
| *SARIMAX (referência)* | 18,29 | 1,30% | — | — | — | — |
| *Ingênuo (referência)* | 20,89 | 1,49% | — | — | — | — |
