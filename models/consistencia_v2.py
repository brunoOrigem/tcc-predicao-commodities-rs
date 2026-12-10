"""Tabela 7.3 do TCC: consistência dos resultados da LSTM v2 nos backtests de 2025 e 2024.

Usa apenas as previsões já salvas (não ajusta nenhum modelo de novo) e calcula, para cada cultura e ano:
- RMSE com todos os dias e só com os dias úteis do período previsto (o dia previsto é origem + h);
- número de origens (de 48) em que a LSTM ensemble teve RMSE menor que cada um dos outros modelos.

Entradas: models/outputs/v2/backtest_<cultura>.csv e backtest_estatisticos_<cultura>.csv (2025)
          e os mesmos arquivos em models/outputs/v2/bt2024/ (2024)
Saída:    models/outputs/v2/consistencia_v2.csv
Uso (na pasta do TCC):  python models/consistencia_v2.py
"""
from pathlib import Path

import pandas as pd

V2 = Path(__file__).resolve().parent / "outputs" / "v2"
LSTM = "LSTM ensemble"
linhas = []
for ano, pasta in [("2025", V2), ("2024", V2 / "bt2024")]:
    for cultura in ["arroz", "trigo"]:
        bt = pd.concat([pd.read_csv(pasta / f"backtest_{cultura}.csv", parse_dates=["origem"]),
                        pd.read_csv(pasta / f"backtest_estatisticos_{cultura}.csv", parse_dates=["origem"])],
                       ignore_index=True)
        bt = bt[~bt["modelo"].str.contains("semente", case=False)]
        bt["data"] = bt["origem"] + pd.to_timedelta(bt["h"], unit="D")
        bt["erro2"] = (bt["real"] - bt["previsto"]) ** 2
        rmse = bt.groupby("modelo")["erro2"].mean() ** 0.5
        rmse_uteis = bt[bt["data"].dt.weekday < 5].groupby("modelo")["erro2"].mean() ** 0.5
        por_origem = (bt.groupby(["modelo", "origem"])["erro2"].mean() ** 0.5).unstack(0)
        for modelo in rmse.index:
            linhas.append({
                "ano": ano, "cultura": cultura, "modelo": modelo,
                "rmse_todos_os_dias": round(rmse[modelo], 4),
                "rmse_dias_uteis": round(rmse_uteis[modelo], 4),
                "origens_lstm_melhor": None if modelo == LSTM else int((por_origem[LSTM] < por_origem[modelo]).sum()),
                "n_origens": len(por_origem),
            })

saida = pd.DataFrame(linhas)
saida.to_csv(V2 / "consistencia_v2.csv", index=False)
print(saida.to_string(index=False))
