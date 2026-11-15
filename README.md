# Previsão de preços de commodities agrícolas do RS

**TCC — Sistemas de Informação | PUCRS** · Bruno Origem Noronha

Previsão do preço diário do **arroz** (R$/saca de 50 kg) e do **trigo** (R$/t) no Rio Grande do Sul para os **próximos 30 dias**, comparando
modelos estatísticos (**SARIMA** e **SARIMAX**) com uma rede neural recorrente (**LSTM**). Os modelos são treinados até 31/01/2026 e avaliados
de 01/02 a 02/03/2026 em horizonte fechado, sem ver nenhum preço do período de teste. Variáveis explicativas: câmbio, IPCA, Selic, clima
das praças produtoras e, no trigo, a paridade de importação (CBOT × dólar).

## Estrutura

```
data/                     dados (não versionados): raw/ → interim/ → processed/
src/
├── data/                 coleta e limpeza (clima, preços, dólar, IPCA, Selic, CBOT)
└── features/             build_features.py: dataset final de cada cultura
notebooks/                análise exploratória (arroz e trigo)
models/
├── sarima_*.ipynb        SARIMA de cada cultura
├── sarimax_*.ipynb       SARIMAX com variáveis exógenas
├── lstm_*.ipynb          LSTM em diferenças com previsão recursiva de 30 dias
├── lstm_sementes.ipynb   LSTM com 10 sementes (métrica oficial = média)
├── rolling_origin.ipynb  avaliação em 6 origens de previsão
├── experimentos/         scripts dos experimentos (rolling origin, arquitetura/variáveis da LSTM, pesos de atenção)
└── outputs/              resultados (ver abaixo)
```

## Ordem de execução

Coloque os arquivos brutos em `data/raw/` (`clima/<praça>/`, `commodities/`, `macroeconomia/`) e rode, a partir da raiz do projeto:

| # | Etapa | Comando |
|---|---|---|
| 1 | Clima (INMET) por praça | `python src/data/make_clima.py` |
| 2 | Limpeza do clima | `python src/data/eda_limpeza.py` |
| 3 | Preços (CEPEA) | `python src/data/limpeza_commodities.py` e `python src/data/limpeza_trigo.py` |
| 4 | Macroeconomia e CBOT | `python src/data/make_dolar.py`, `make_ipca.py`, `make_selic.py` e `make_cbot_trigo.py` |
| 5 | Dataset final | `python src/features/build_features.py` |
| 6 | Modelos | notebooks em `models/`: `sarima_*` → `sarimax_*` → `lstm_*` → `lstm_sementes` |
| 7 | Várias origens | `python models/experimentos/rolling_origin.py` e depois `models/rolling_origin.ipynb` |
| 8 | Erro por horizonte (7, 15 e 30 dias) | `python models/experimentos/erro_por_horizonte.py` (só lê as previsões do passo 7) |
| 9 | Experimentos da LSTM | `bash models/experimentos/rodar_experimentos.sh` (etapas 1 a 3; pode ser retomado) |

Os passos 7 e 9 levam horas e retomam de onde pararam se forem interrompidos.

## Ambiente com Docker

```
docker compose up --build
```

Abre o Jupyter em <http://localhost:8888> com o projeto montado em `/app`. Sem Docker: `pip install -r requirements.txt`.

## Resultados

- **Oficiais** — `models/outputs/`: métricas (`metricas_sarima_*`, `metricas_sarimax_*`, `metricas_lstm_*` = média de 10 sementes),
  previsões e gráficos de cada modelo.
- **Experimentos** — `models/outputs/experimentos/`: `relatorio_experimentos_lstm.md` (resumo e tabelas), `etapa1/` (arquitetura),
  `etapa2/` (variáveis), `etapa3/` (previsão direta) e `rolling_origin/` (avaliação em 6 origens, incluindo o erro por horizonte em
  `metricas_por_horizonte.csv` e `erro_por_horizonte.png`).
- **Sementes da LSTM** — teste oficial de 30 dias (`lstm_sementes.ipynb`): 10 (42 e 1 a 9); *rolling origin*: 5 (42 e 1 a 4);
  experimentos: Etapa 1 = 10, Etapa 2 = 5 e Etapa 3 = 10.
