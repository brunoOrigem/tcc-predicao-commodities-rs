## Etapa 3 — Previsão direta dos 30 dias (10 sementes)


### Arroz (R\$/saca)

| Configuração | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | Sementes < SARIMAX | Sementes < ingênuo |
|---|---|---|---|---|---|---|
| direta_b | 0,607 ± 0,493 | 0,94% | 0,208 | 0,0233 | 6/10 | 7/10 |
| *SARIMA (referência)* | 0,466 | 0,64% | — | — | — | — |
| *SARIMAX (referência)* | 0,466 | 0,64% | — | — | — | — |
| *Ingênuo (referência)* | 0,953 | 1,46% | — | — | — | — |

### Trigo (R\$/t)

| Configuração | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | Sementes < SARIMAX | Sementes < ingênuo |
|---|---|---|---|---|---|---|
| direta_c | 27,04 ± 5,74 | 2,00% | 26,99 | 0,4610 | 1/10 | 2/10 |
| *SARIMA (referência)* | 19,29 | 1,35% | — | — | — | — |
| *SARIMAX (referência)* | 18,29 | 1,30% | — | — | — | — |
| *Ingênuo (referência)* | 20,89 | 1,49% | — | — | — | — |
