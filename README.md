# Previsão de preços de commodities agrícolas do RS

**TCC — Sistemas de Informação | PUCRS** · Bruno Origem Noronha

Previsão do preço diário do **arroz** (R$/saca de 50 kg) e do **trigo** (R$/t) no Rio Grande do Sul para os **próximos 30 dias**,
comparando modelos estatísticos (**SARIMA** e **SARIMAX**) com uma rede neural recorrente (**LSTM**), além de três referências
simples (**ETS amortecido**, **tendência de 30 dias** e **ingênuo**).

O resultado principal vem de um **backtest com origem móvel**: os modelos são ajustados uma única vez até 31/01 e fazem
48 previsões semanais de 30 dias ao longo do ano seguinte, usando apenas informações conhecidas em cada data. O backtest foi
feito em **2025** (ajuste até 31/01/2025) e repetido em **2024** (ajuste até 31/01/2024). Uma previsão de **01/02 a 02/03/2026**
(ajuste até 31/01/2026) é usada como estudo de caso.

O trabalho tem duas versões da LSTM:

- **Primeira versão** (`lstm_arroz.ipynb`, `lstm_trigo.ipynb`, `lstm_sementes.ipynb`): previsão recursiva com variáveis em nível,
  incluindo IPCA e Selic, avaliada só em fevereiro de 2026. Os testes dessa versão estão no Apêndice A do TCC.
- **Versão revisada (v2, resultado principal)** (`lstm_arroz_v2.ipynb`, `lstm_trigo_v2.ipynb`): previsão direta dos 30 dias,
  variáveis estacionárias (retornos do preço, do dólar e, no trigo, da paridade de importação; chuva acumulada; sazonalidade),
  ensemble de 10 sementes. **Não usa IPCA nem Selic.**

O SARIMAX usa como variável exógena a chuva no arroz e a paridade de importação (CBOT × dólar) no trigo, com 30 dias de atraso.

## Estrutura

```
data/                       dados (não versionados): raw/ → interim/ → processed/
src/
├── data/                   coleta e limpeza (clima, preços, dólar, IPCA, Selic, CBOT)
└── features/               build_features.py: dataset final de cada cultura
notebooks/                  análise exploratória (arroz e trigo)
models/
├── sarima_*.ipynb          SARIMA de cada cultura (escolha da ordem)
├── sarimax_*.ipynb         SARIMAX com variáveis exógenas
├── lstm_*.ipynb            LSTM — primeira versão
├── lstm_sementes.ipynb     primeira versão com 10 sementes
├── rolling_origin.ipynb    primeira versão em 6 origens bimestrais
├── lstm_*_v2.ipynb         LSTM revisada (v2): backtest de 2025 e previsão de fev/2026
├── backtest_estatisticos_v2.py   SARIMA e SARIMAX no mesmo backtest da v2
├── comparacao_v2.py        métricas do backtest de 2025 e de fev/2026 (Tabelas 7.1 e 7.4)
├── intervalo_simetrico_v2.py     intervalo de 80% da previsão de fev/2026
├── backtest_2024_v2.py     repete o backtest em 2024 (Tabela 7.2)
├── consistencia_v2.py      RMSE só nos dias úteis e origens em que a LSTM errou menos (Tabela 7.3)
├── experimentos/           scripts dos testes da primeira versão
└── outputs/                resultados (ver abaixo)
```

## Ordem de execução

Coloque os arquivos brutos em `data/raw/` (`clima/<praça>/`, `commodities/`, `macroeconomia/`). As fontes e os links de acesso
estão no Apêndice B do TCC. Rode, a partir da raiz do projeto:

| # | Etapa | Comando |
|---|---|---|
| 1 | Clima (INMET) por praça | `python src/data/make_clima.py` |
| 2 | Limpeza do clima | `python src/data/eda_limpeza.py` |
| 3 | Preços (CEPEA) | `python src/data/limpeza_commodities.py` e `python src/data/limpeza_trigo.py` |
| 4 | Macroeconomia e CBOT | `python src/data/make_dolar.py`, `make_ipca.py`, `make_selic.py` e `make_cbot_trigo.py` |
| 5 | Dataset final | `python src/features/build_features.py` |
| 6 | Modelos estatísticos | notebooks `models/sarima_*` e `models/sarimax_*` |
| 7 | LSTM revisada | notebooks `models/lstm_arroz_v2.ipynb` e `models/lstm_trigo_v2.ipynb` |
| 8 | SARIMA e SARIMAX no backtest | `python models/backtest_estatisticos_v2.py` |
| 9 | Comparação 2025 e fev/2026 | `python models/comparacao_v2.py` e depois `python models/intervalo_simetrico_v2.py` |
| 10 | Backtest de 2024 | `python models/backtest_2024_v2.py` |
| 11 | Consistência (Tabela 7.3) | `python models/consistencia_v2.py` |

Primeira versão da LSTM (opcional, Apêndice A): notebooks `lstm_*` → `lstm_sementes`, depois
`python models/experimentos/rolling_origin.py`, `models/rolling_origin.ipynb` e
`bash models/experimentos/rodar_experimentos.sh` (etapas 1 a 3). Esses passos levam horas e retomam de onde pararam.

Os scripts de comparação também geram arquivos `diebold_mariano_*.csv`. O teste de Diebold-Mariano foi retirado da versão final
do TCC, a pedido da banca, e esses arquivos não são usados no texto.

## Ambiente com Docker

```
docker compose up --build
```

Abre o Jupyter em <http://localhost:8888> com o projeto montado em `/app`. Sem Docker: `pip install -r requirements.txt`.

## Resultados

- **Versão revisada (resultado principal)** — `models/outputs/v2/`:
  - `backtest_*.csv` e `backtest_estatisticos_*.csv`: previsões de cada modelo em cada origem do backtest de 2025;
  - `metricas_backtest_v2.csv` e `metricas_horizonte_v2.csv`: métricas de 2025 (Tabela 7.1);
  - `oficial_*.csv` e `metricas_fev2026_v2.csv`: previsão de fevereiro de 2026 (Tabela 7.4);
  - `consistencia_v2.csv`: RMSE só nos dias úteis e contagem de origens (Tabela 7.3);
  - `relatorio_v2.md`: relatório da versão revisada;
  - `bt2024/`: os mesmos arquivos para o backtest de 2024 (Tabela 7.2).
- **Primeira versão** — `models/outputs/`: métricas, previsões e gráficos de cada modelo (média de 10 sementes).
- **Testes da primeira versão** — `models/outputs/experimentos/`: `relatorio_experimentos_lstm.md`, `etapa1/` (arquitetura),
  `etapa2/` (variáveis), `etapa3/` (previsão direta) e `rolling_origin/` (6 origens bimestrais).
