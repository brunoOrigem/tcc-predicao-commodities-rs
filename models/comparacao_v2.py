"""Etapas 4 e 5 (v2): comparação da LSTM v2 com SARIMA, SARIMAX, ETS e ingênuo no mesmo backtest de 2025 (48 origens semanais)
e na previsão oficial de 01/02 a 02/03/2026.

Entradas (models/outputs/v2/), geradas por lstm_<cultura>_v2.ipynb e backtest_estatisticos_v2.py:
    backtest_<cultura>.csv, backtest_estatisticos_<cultura>.csv, oficial_<cultura>.csv, oficial_estatisticos_<cultura>.csv

Saídas (models/outputs/v2/):
    metricas_backtest_v2.csv     RMSE sobre todas as previsões, MAE, MAPE, RMSE médio por origem, % de origens melhores que o ingênuo
    metricas_horizonte_v2.csv    RMSE acumulado até 7, 15 e 30 dias (todas as origens)
    diebold_mariano_v2.csv       LSTM ensemble contra cada modelo (Newey-West com 4 defasagens + correção de Harvey)
    metricas_fev2026_v2.csv      previsão oficial de fevereiro/2026
    dispersao_sementes_v2.csv    RMSE das sementes individuais (média ± desvio) contra o ensemble
    v2_<cultura>.png             RMSE por horizonte no backtest + previsão oficial de fev/2026

Uso (na pasta do TCC):  python models/comparacao_v2.py
"""
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE = Path(__file__).resolve().parents[1]
V2 = BASE / "models" / "outputs" / "v2"
PROC = BASE / "data" / "processed"
CULTURAS = {"arroz": "R$/saca", "trigo": "R$/t"}
HORIZONTE = 30
LAGS_NW = 4                       # origens semanais com horizonte de 30 dias se sobrepõem em até 4 semanas
SARIMAX_NOME = "SARIMAX (exógena com 30 dias de atraso)"
MODELOS = ["LSTM ensemble", "SARIMA", SARIMAX_NOME, "ETS amortecido", "Tendência 30 dias", "Ingênuo"]
CORES = {"LSTM ensemble": "#eb6834", "SARIMA": "#52514e", SARIMAX_NOME: "#2a78d6", "ETS amortecido": "#1a9e77",
         "Tendência 30 dias": "#b0aea9", "Ingênuo": "#9a9893"}
ESTILO = {"Ingênuo": "--", "Tendência 30 dias": ":"}


def rotulo(m):
    return "SARIMAX (exógena 30 dias atrasada)" if m == SARIMAX_NOME else m


def carregar(cultura):
    bt = pd.concat([pd.read_csv(V2 / f"backtest_{cultura}.csv", parse_dates=["origem"]),
                    pd.read_csv(V2 / f"backtest_estatisticos_{cultura}.csv", parse_dates=["origem"])], ignore_index=True)
    of = pd.concat([pd.read_csv(V2 / f"oficial_{cultura}.csv", parse_dates=["data"]),
                    pd.read_csv(V2 / f"oficial_estatisticos_{cultura}.csv", parse_dates=["data"])], ignore_index=True)
    # Os dois arquivos têm de usar as mesmas origens e o mesmo preço real
    origens = {m: set(g["origem"]) for m, g in bt.groupby("modelo")}
    assert len({frozenset(v) for v in origens.values()}) == 1, "origens diferentes entre modelos"
    ref = bt.query("modelo == 'Ingênuo'").set_index(["origem", "h"])["real"]
    dif = (bt.set_index(["origem", "h"])["real"] - ref.reindex(bt.set_index(["origem", "h"]).index)).abs().max()
    assert dif < 1e-3, f"preço real diferente entre arquivos ({dif})"
    return bt, of


def metricas(real, prev):
    e = np.asarray(real) - np.asarray(prev)
    return {"RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)), "MAPE": np.mean(np.abs(e / np.asarray(real))) * 100}


def resumo_backtest(bt, cultura):
    rmse_origem = bt.groupby(["modelo", "origem"]).apply(lambda g: np.sqrt(np.mean((g["real"] - g["previsto"]) ** 2))).unstack(0)
    linhas = []
    for m in MODELOS:
        g = bt.query("modelo == @m")
        linhas.append({"cultura": cultura, "modelo": m, **metricas(g["real"], g["previsto"]),
                       "RMSE_medio_por_origem": rmse_origem[m].mean(),
                       "pct_origens_melhor_que_ingenuo": (rmse_origem[m] < rmse_origem["Ingênuo"]).mean() * 100 if m != "Ingênuo" else np.nan,
                       "n_origens": rmse_origem[m].notna().sum()})
    return pd.DataFrame(linhas), rmse_origem


def dispersao_sementes(bt, of, cultura):
    sem_bt = [metricas(g["real"], g["previsto"])["RMSE"] for _, g in bt[bt["modelo"].str.match(r"LSTM semente \d+$")].groupby("modelo")]
    sem_of = [metricas(g["real"], g["previsto"])["RMSE"] for _, g in of[of["modelo"].str.match(r"LSTM semente \d+$")].groupby("modelo")]
    ens_bt = bt.query("modelo == 'LSTM ensemble'"); ens_of = of.query("modelo == 'LSTM ensemble'")
    return {"cultura": cultura, "n_sementes": len(sem_bt),
            "backtest_RMSE_sementes_media": np.mean(sem_bt), "backtest_RMSE_sementes_desvio": np.std(sem_bt, ddof=1),
            "backtest_RMSE_sementes_min": np.min(sem_bt), "backtest_RMSE_sementes_max": np.max(sem_bt),
            "backtest_RMSE_ensemble": metricas(ens_bt["real"], ens_bt["previsto"])["RMSE"],
            "fev2026_RMSE_sementes_media": np.mean(sem_of), "fev2026_RMSE_sementes_desvio": np.std(sem_of, ddof=1),
            "fev2026_RMSE_sementes_min": np.min(sem_of), "fev2026_RMSE_sementes_max": np.max(sem_of),
            "fev2026_RMSE_ensemble": metricas(ens_of["real"], ens_of["previsto"])["RMSE"]}


def diebold_mariano(perda_a, perda_b, lags=LAGS_NW):
    """DM com variância de Newey-West (Bartlett, `lags` defasagens) e correção de Harvey, Leybourne e Newbold (1997).
    d = perda_a − perda_b; d < 0 indica que o modelo A é melhor. p-valor bilateral pela t de Student com n − 1 graus de liberdade."""
    d = np.asarray(perda_a) - np.asarray(perda_b)
    n, dbar = len(d), d.mean()
    dc = d - dbar
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(lags + 1)]
    v = gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))
    dm = dbar / np.sqrt(v / n)
    h = lags + 1                                            # horizonte equivalente às defasagens consideradas
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(hln), df=n - 1)
    return dbar, dm, hln, p, n


def testes_dm(bt, cultura):
    mse = bt.groupby(["modelo", "origem"]).apply(lambda g: np.mean((g["real"] - g["previsto"]) ** 2)).unstack(0)
    linhas = []
    for m in MODELOS[1:]:
        dbar, dm, hln, p, n = diebold_mariano(mse["LSTM ensemble"], mse[m])
        melhor = ("LSTM ensemble" if dbar < 0 else rotulo(m)) if p < 0.05 else "sem diferença significativa"
        linhas.append({"cultura": cultura, "comparacao": f"LSTM ensemble × {rotulo(m)}", "n_origens": n,
                       "dif_media_perda": dbar, "DM": dm, "DM_Harvey": hln, "p_valor": p,
                       "menor_perda_media": "LSTM ensemble" if dbar < 0 else rotulo(m), "melhor_5pct": melhor})
    return pd.DataFrame(linhas)


def por_horizonte(bt, cultura):
    linhas, curvas = [], {}
    for m in MODELOS:
        g = bt.query("modelo == @m")
        se = (g["real"] - g["previsto"]) ** 2
        curvas[m] = [np.sqrt(se[g["h"] <= h].mean()) for h in range(1, HORIZONTE + 1)]
        linhas.append({"cultura": cultura, "modelo": m, **{f"RMSE_ate_{h}d": np.sqrt(se[g["h"] <= h].mean()) for h in (7, 15, 30)}})
    return pd.DataFrame(linhas), curvas


def fev2026(of, cultura):
    linhas = []
    for m in MODELOS:
        g = of.query("modelo == @m")
        linhas.append({"cultura": cultura, "modelo": m, **metricas(g["real"], g["previsto"])})
    return pd.DataFrame(linhas)


def grafico(cultura, curvas, of, n_origens, tabela_fev):
    unidade = CULTURAS[cultura]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    h = np.arange(1, HORIZONTE + 1)
    for m in MODELOS:
        ax1.plot(h, curvas[m], color=CORES[m], ls=ESTILO.get(m, "-"), lw=2.4 if m == "LSTM ensemble" else 1.6, label=rotulo(m))
    for marca in (7, 15, 30):
        ax1.axvline(marca, color="gray", ls=":", lw=0.9)
    ax1.set_title(f"Backtest 2025 ({n_origens} origens semanais): RMSE acumulado até h")
    ax1.set_xlabel("Horizonte h (dias após a origem)")
    ax1.set_ylabel(f"RMSE dos dias 1 a h ({unidade})")
    ax1.set_xlim(0.5, HORIZONTE + 0.5); ax1.set_ylim(0, None)
    ax1.legend(fontsize=8, loc="upper left")

    preco = pd.read_csv(PROC / f"dataset_final_{cultura}.csv", parse_dates=["data"], index_col="data")["preco_brl"]
    T = of["data"].min() - pd.Timedelta(days=1)
    ax2.plot(preco.loc[T - pd.Timedelta(days=60):T], color="#52514e", lw=1.3, label="Real — últimos 60 dias do treino")
    real = of.query("modelo == 'LSTM ensemble'").set_index("data")["real"]
    ax2.plot(real, color="#2a78d6", lw=2.4, label="Real — fev/2026")
    for i, (_, g) in enumerate(of[of["modelo"].str.match(r"LSTM semente \d+$")].groupby("modelo")):
        ax2.plot(g["data"], g["previsto"], color="#eb6834", lw=0.7, alpha=0.3, label="LSTM — sementes" if i == 0 else None)
    inf = of.query("modelo == 'LSTM inferior 80%'").set_index("data")["previsto"]
    sup = of.query("modelo == 'LSTM superior 80%'").set_index("data")["previsto"]
    ax2.fill_between(inf.index, inf.values, sup.reindex(inf.index).values, color="#eb6834", alpha=0.13, label="LSTM — intervalo de 80%")
    r = tabela_fev.set_index("modelo")["RMSE"]
    for m, ls, lw in [("LSTM ensemble", "--", 2.4), ("SARIMA", "-", 1.6), ("ETS amortecido", "-.", 1.6)]:
        g = of.query("modelo == @m").set_index("data")["previsto"]
        ax2.plot(g, color=CORES[m], ls=ls, lw=lw, label=f"{m} — RMSE {r[m]:.2f}")
    ax2.axvline(T, color="gray", ls=":", lw=1)
    ax2.set_title("Previsão oficial de 30 dias a partir de 31/01/2026")
    ax2.set_xlabel("Data"); ax2.set_ylabel(f"Preço ({unidade})")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax2.legend(fontsize=8, loc="upper left")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{'Arroz' if cultura == 'arroz' else 'Trigo (RS)'} — LSTM v2 (MIMO, ensemble de 10 sementes) contra os modelos estatísticos", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(V2 / f"v2_{cultura}.png", dpi=200)
    plt.close(fig)


def fmt(x, c=2):
    return "—" if pd.isna(x) else f"{x:,.{c}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main():
    res = {k: [] for k in ("bt", "hz", "dm", "fev", "sem")}
    for cultura in CULTURAS:
        bt, of = carregar(cultura)
        resumo, _ = resumo_backtest(bt, cultura)
        hz, curvas = por_horizonte(bt, cultura)
        fev = fev2026(of, cultura)
        res["bt"].append(resumo); res["hz"].append(hz); res["dm"].append(testes_dm(bt, cultura))
        res["fev"].append(fev); res["sem"].append(dispersao_sementes(bt, of, cultura))
        grafico(cultura, curvas, of, int(resumo["n_origens"].iloc[0]), fev)
    saidas = {"bt": "metricas_backtest_v2.csv", "hz": "metricas_horizonte_v2.csv", "dm": "diebold_mariano_v2.csv",
              "fev": "metricas_fev2026_v2.csv", "sem": "dispersao_sementes_v2.csv"}
    tabelas = {k: (pd.concat(v, ignore_index=True) if k != "sem" else pd.DataFrame(v)) for k, v in res.items()}
    for k, arq in saidas.items():
        tabelas[k].round(4).to_csv(V2 / arq, index=False)

    # Tabelas em markdown para o relatório
    for cultura, unidade in CULTURAS.items():
        u = unidade.replace("$", "\\$")
        b = tabelas["bt"].query("cultura == @cultura").set_index("modelo")
        print(f"\n### {cultura.capitalize()} — backtest 2025 ({int(b['n_origens'].iloc[0])} origens × 30 dias, {u})\n")
        print("| Modelo | RMSE | MAE | MAPE | RMSE médio por origem | Origens melhores que o ingênuo |")
        print("|---|---|---|---|---|---|")
        for m, x in b.iterrows():
            print(f"| {rotulo(m)} | {fmt(x['RMSE'])} | {fmt(x['MAE'])} | {fmt(x['MAPE'])}% | {fmt(x['RMSE_medio_por_origem'])} | "
                  f"{'—' if pd.isna(x['pct_origens_melhor_que_ingenuo']) else fmt(x['pct_origens_melhor_que_ingenuo'], 0) + '%'} |")
        z = tabelas["hz"].query("cultura == @cultura").set_index("modelo")
        print(f"\n| Modelo | Até 7 dias | Até 15 dias | Até 30 dias |\n|---|---|---|---|")
        for m, x in z.iterrows():
            print(f"| {rotulo(m)} | {fmt(x['RMSE_ate_7d'])} | {fmt(x['RMSE_ate_15d'])} | {fmt(x['RMSE_ate_30d'])} |")
        d = tabelas["dm"].query("cultura == @cultura")
        print(f"\n| Comparação | Diferença média de perda | DM (Harvey) | p-valor | Menor perda | Conclusão (5%) |\n|---|---|---|---|---|---|")
        for _, x in d.iterrows():
            print(f"| {x['comparacao']} | {fmt(x['dif_media_perda'])} | {fmt(x['DM_Harvey'])} | {fmt(x['p_valor'], 3)} | "
                  f"{x['menor_perda_media']} | {x['melhor_5pct']} |")
        f = tabelas["fev"].query("cultura == @cultura").set_index("modelo")
        print(f"\n| Modelo (fev/2026) | RMSE | MAE | MAPE |\n|---|---|---|---|")
        for m, x in f.iterrows():
            print(f"| {rotulo(m)} | {fmt(x['RMSE'])} | {fmt(x['MAE'])} | {fmt(x['MAPE'])}% |")
    print("\n" + tabelas["sem"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
