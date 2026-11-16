"""Recalcula o intervalo empírico de 80% da previsão oficial (01/02 a 02/03/2026) da LSTM v2.

Versão simétrica: para cada horizonte h, q_h é o quantil de 80% do erro absoluto em log,
|ln(P_real / P_previsto)|, das 48 origens do backtest de 2025. O intervalo é P_previsto * exp(±q_h).
A versão anterior (quantis de 10% e 90% do erro com sinal) herdava o viés de queda do arroz em 2025.
Atualiza as linhas 'LSTM inferior 80%' e 'LSTM superior 80%' de outputs/v2/oficial_<cultura>.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

V2 = Path(__file__).resolve().parent / "outputs" / "v2"

for cultura in ["arroz", "trigo"]:
    bt = pd.read_csv(V2 / f"backtest_{cultura}.csv")
    g = bt[bt["modelo"] == "LSTM ensemble"].copy()
    g["erro_abs"] = np.log(g["real"] / g["previsto"]).abs()
    q = g.groupby("h")["erro_abs"].quantile(0.80).sort_index().values

    of = pd.read_csv(V2 / f"oficial_{cultura}.csv")
    prev = of[of["modelo"] == "LSTM ensemble"].reset_index(drop=True)
    for nome, sinal in [("LSTM inferior 80%", -1), ("LSTM superior 80%", 1)]:
        idx = of.index[of["modelo"] == nome]
        of.loc[idx, "previsto"] = (prev["previsto"] * np.exp(sinal * q)).round(4).values
    of.to_csv(V2 / f"oficial_{cultura}.csv", index=False)

    inf = of[of["modelo"] == "LSTM inferior 80%"]["previsto"].values
    sup = of[of["modelo"] == "LSTM superior 80%"]["previsto"].values
    cob = np.mean((prev["real"].values >= inf) & (prev["real"].values <= sup))
    print(f"{cultura}: meia largura em h=30 = ±{100 * (np.exp(q[-1]) - 1):.1f}% | cobertura em fev/2026 = {cob:.0%}")
