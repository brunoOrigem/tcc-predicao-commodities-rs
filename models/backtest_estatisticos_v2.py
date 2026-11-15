"""Etapa 2 (v2): SARIMA e SARIMAX no mesmo backtest da LSTM v2 (arroz e trigo).

Protocolo (o mesmo princípio da LSTM v2, treinada uma única vez):
- Ajuste dos parâmetros só até 31/01/2025. Para cada origem T (01/02/2025 a 01/01/2026, a cada 7 dias, 48 origens), o modelo
  ajustado é aplicado à série até T com res.apply(...) — sem reestimar os parâmetros — e prevê os 30 dias seguintes.
- Previsão oficial: parâmetros ajustados até 31/01/2026 e previsão de 01/02 a 02/03/2026.
- SARIMA(1,1,1)(1,0,1)[7] e SARIMAX com a mesma ordem e exógena defasada em 30 dias, para que todo o horizonte de 30 dias
  seja conhecido na origem: arroz = precipitacao_mm (média das praças) com shift(30); trigo = paridade de importação
  (cbot_usd_t × dolar_venda, alinhados por data com forward fill, como em sarimax_trigo.ipynb) com shift(30).
- Nenhuma informação posterior à origem entra na previsão: a série é cortada em T e a exógena dos 30 dias seguintes
  corresponde a valores observados até T.

Saídas (models/outputs/v2/):
- backtest_estatisticos_<cultura>.csv   origem, modelo, h, real, previsto
- oficial_estatisticos_<cultura>.csv    data, modelo, real, previsto

Uso (na pasta do TCC):  python models/backtest_estatisticos_v2.py [--culturas arroz trigo]
Backtest de outro ano (opcional): --fim-treino-bt 2024-01-31 --saida models/outputs/v2/bt2024 --sem-oficial
(origens de fim-treino-bt + 1 dia até fim-treino-bt + 1 ano − 30 dias, a cada 7 dias)
"""
import argparse
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
SAIDA = BASE / "models" / "outputs" / "v2"

ORDEM, ORDEM_SAZONAL = (1, 1, 1), (1, 0, 1, 7)
HORIZONTE = 30
DEFASAGEM_EXOG = 30
FIM_TREINO_BT = pd.Timestamp("2025-01-31")
FIM_TREINO = pd.Timestamp("2026-01-31")
# Mesmas origens da LSTM v2: de 01/02/2025 até 31/01/2026 − 30 dias, a cada 7 dias
ORIGENS_BT = pd.date_range(FIM_TREINO_BT + pd.Timedelta(days=1), FIM_TREINO - pd.Timedelta(days=HORIZONTE), freq="7D")


def ler(nome):
    return pd.read_csv(PROC / nome, parse_dates=["data"], index_col="data")


def series(cultura):
    """Preço diário (mesma série da LSTM v2) e exógena defasada em 30 dias."""
    dados = ler(f"dataset_final_{cultura}.csv").asfreq("D")
    y = dados["preco_brl"]
    if cultura == "arroz":
        exog = dados["precipitacao_mm"].shift(DEFASAGEM_EXOG).rename("precipitacao_lag_30")
    else:
        dolar, cbot = ler("dolar_limpo.csv"), ler("cbot_trigo_limpo.csv")
        macro = dolar[["dolar_venda"]].join(cbot["cbot_usd_t"], how="left").asfreq("D").ffill()
        exog = (macro["cbot_usd_t"] * macro["dolar_venda"]).shift(DEFASAGEM_EXOG).rename("paridade_lag_30").reindex(y.index)
    inicio = exog.first_valid_index()
    y, exog = y.loc[inicio:], exog.loc[inicio:].to_frame()
    assert y.notna().all() and exog.notna().all().all()
    return y, exog


def ajustar(y, exog, fim):
    mod = SARIMAX(endog=y.loc[:fim], exog=None if exog is None else exog.loc[:fim], order=ORDEM, seasonal_order=ORDEM_SAZONAL)
    return mod.fit(disp=False, maxiter=200)


def prever(res, y, exog, origem):
    datas = pd.date_range(origem + pd.Timedelta(days=1), periods=HORIZONTE, freq="D")
    r = res.apply(y.loc[:origem], exog=None if exog is None else exog.loc[:origem])   # mesmos parâmetros, série até T
    f = r.forecast(HORIZONTE, exog=None if exog is None else exog.loc[datas])
    return datas, np.asarray(f)


def rodar(cultura, sem_oficial=False):
    y, exog = series(cultura)
    linhas_bt, linhas_of, log = [], [], []
    for nome, ex in [("SARIMA", None), ("SARIMAX (exógena com 30 dias de atraso)", exog)]:
        t0 = time.time()
        res = ajustar(y, ex, FIM_TREINO_BT)
        for o in ORIGENS_BT:
            datas, p = prever(res, y, ex, o)
            linhas_bt += [(o, nome, k + 1, y.loc[d], p[k]) for k, d in enumerate(datas)]
        t_bt = time.time() - t0
        res_of = None
        if not sem_oficial:
            res_of = ajustar(y, ex, FIM_TREINO)
            datas, p = prever(res_of, y, ex, FIM_TREINO)
            linhas_of += [(d, nome, y.loc[d], p[k]) for k, d in enumerate(datas)]
        log.append({"cultura": cultura, "modelo": nome, "convergiu_bt": res.mle_retvals["converged"],
                    "convergiu_oficial": None if res_of is None else res_of.mle_retvals["converged"],
                    "segundos": round(time.time() - t0, 1),
                    "segundos_backtest": round(t_bt, 1),
                    "parametros_bt": "; ".join(f"{k} = {v:.4f}" for k, v in res.params.items())})
    bt = pd.DataFrame(linhas_bt, columns=["origem", "modelo", "h", "real", "previsto"])
    of = pd.DataFrame(linhas_of, columns=["data", "modelo", "real", "previsto"])
    bt.round(4).to_csv(SAIDA / f"backtest_estatisticos_{cultura}.csv", index=False, date_format="%Y-%m-%d")
    if not sem_oficial:
        of.round(4).to_csv(SAIDA / f"oficial_estatisticos_{cultura}.csv", index=False, date_format="%Y-%m-%d")
    return bt, of, pd.DataFrame(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--culturas", nargs="+", default=["arroz", "trigo"])
    ap.add_argument("--fim-treino-bt", default=None, help="corte do backtest (padrão 2025-01-31)")
    ap.add_argument("--saida", default=None, help="pasta de saída (padrão models/outputs/v2)")
    ap.add_argument("--sem-oficial", action="store_true", help="não faz a previsão oficial de fev/2026")
    args = ap.parse_args()
    global SAIDA, FIM_TREINO_BT, ORIGENS_BT
    if args.saida:
        SAIDA = BASE / args.saida
    if args.fim_treino_bt:
        FIM_TREINO_BT = pd.Timestamp(args.fim_treino_bt)
        fim_origens = FIM_TREINO_BT + pd.DateOffset(years=1) - pd.Timedelta(days=HORIZONTE)
        ORIGENS_BT = pd.date_range(FIM_TREINO_BT + pd.Timedelta(days=1), fim_origens, freq="7D")
    SAIDA.mkdir(parents=True, exist_ok=True)
    print(f"{len(ORIGENS_BT)} origens: {ORIGENS_BT[0]:%d/%m/%Y} a {ORIGENS_BT[-1]:%d/%m/%Y}")
    for cultura in args.culturas:
        t0 = time.time()
        bt, of, log = rodar(cultura, sem_oficial=args.sem_oficial)
        rmse = lambda g: np.sqrt(np.mean((g["real"] - g["previsto"]) ** 2))
        print(f"\n{cultura.upper()} ({time.time() - t0:.0f} s)")
        print(f"  Backtest {ORIGENS_BT[0].year} (RMSE sobre todas as previsões): "
              + " | ".join(f"{m} = {rmse(g):.2f}" for m, g in bt.groupby("modelo", sort=False)))
        if not args.sem_oficial:
            print("  Fevereiro/2026: " + " | ".join(f"{m} = {rmse(g):.2f}" for m, g in of.groupby("modelo", sort=False)))
        print(log.drop(columns="parametros_bt").to_string(index=False))
        log.to_csv(SAIDA / f"log_estatisticos_{cultura}.csv", index=False)


if __name__ == "__main__":
    main()
