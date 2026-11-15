## Etapa 1 — Ablação da arquitetura (10 sementes)


### Arroz (R\$/saca)

| Configuração | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | Sementes < SARIMAX | Sementes < ingênuo |
|---|---|---|---|---|---|---|
| A — LSTM(64) + Dropout 0,2 (atual) | 1,157 ± 0,848 | 1,78% | 0,882 | 0,0126 | 3/10 | 5/10 |
| B — LSTM(64) + LSTM(32), Dropout 0,2 | 1,715 ± 0,773 | 2,67% | 1,518 | 0,0052 | 1/10 | 2/10 |
| C — LSTM(64), sem Dropout | 2,144 ± 1,680 | 3,37% | 1,494 | 0,0184 | 0/10 | 3/10 |
| D — LSTM(64) + LSTM(32), sem Dropout | 1,508 ± 1,128 | 2,35% | 0,255 | 0,0118 | 0/10 | 4/10 |
| *SARIMA (referência)* | 0,466 | 0,64% | — | — | — | — |
| *SARIMAX (referência)* | 0,466 | 0,64% | — | — | — | — |
| *Ingênuo (referência)* | 0,953 | 1,46% | — | — | — | — |

### Trigo (R\$/t)

| Configuração | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | Sementes < SARIMAX | Sementes < ingênuo |
|---|---|---|---|---|---|---|
| A — LSTM(64) + Dropout 0,2 (atual) | 20,73 ± 11,25 | 1,51% | 20,41 | 0,1652 | 4/10 | 5/10 |
| B — LSTM(64) + LSTM(32), Dropout 0,2 | 16,35 ± 5,86 | 1,18% | 16,06 | 0,1200 | 6/10 | 7/10 |
| C — LSTM(64), sem Dropout | 50,59 ± 29,39 | 3,98% | 50,46 | 0,3902 | 1/10 | 1/10 |
| D — LSTM(64) + LSTM(32), sem Dropout | 37,04 ± 26,29 | 2,87% | 34,85 | 0,2479 | 2/10 | 3/10 |
| *SARIMA (referência)* | 19,29 | 1,35% | — | — | — | — |
| *SARIMAX (referência)* | 18,29 | 1,30% | — | — | — | — |
| *Ingênuo (referência)* | 20,89 | 1,49% | — | — | — | — |
