"""Erro por horizonte de previsão (7, 15 e 30 dias) na avaliação com várias origens (rolling origin).

Não retreina nenhum modelo: lê as previsões de 30 dias já gravadas por rolling_origin.py em
models/outputs/experimentos/rolling_origin/rolling_origin_previsoes.csv e mede o erro acumulado até cada
horizonte h (h = dias entre a data prevista e a origem, de 1 a 30).

Modelos: SARIMA, SARIMAX, LSTM (5 sementes) e Ingênuo (preço real na data da origem, lido de
data/processed/dataset_final_<cultura>.csv, repetido nos 30 dias).

Cálculo: RMSE, MAE e MAPE por execução (cultura, modelo, origem, semente) usando os dias 1..h; na LSTM, média
entre as sementes de cada origem; depois média (e desvio) entre as 6 origens. Os valores de h = 30 são
conferidos com resumo_rolling_origin.csv antes de gravar qualquer saída.

Saídas (em models/outputs/experimentos/rolling_origin/):
- metricas_por_horizonte.csv
- erro_por_horizonte.png

Uso (na pasta do TCC):  python models/experimentos/erro_por_horizonte.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
PROC = BASE / "data" / "processed"
ROLLING = BASE / "models" / "outputs" / "experimentos" / "rolling_origin"

CULTURAS = {"arroz": "R$/saca", "trigo": "R$/t"}
MODELOS = ["SARIMA", "SARIMAX", "LSTM", "Ingênuo"]
HORIZONTES = [7, 15, 30]
HORIZONTE_MAX = 30
CORES = {"SARIMA": "#52514e", "SARIMAX": "#2a78d6", "LSTM": "#eb6834", "Ingênuo": "#9a9893"}
ESTILO = {"SARIMA": "-", "SARIMAX": "-", "LSTM": "-", "Ingênuo": "--"}


def carregar_previsoes():
    prev = pd.read_csv(ROLLING / "rolling_origin_previsoes.csv", parse_dates=["origem", "data"])
    # Ingênuo: preço real na data da origem, repetido nos 30 dias do horizonte
    linhas = []
    for cultura in CULTURAS:
        preco = pd.read_csv(PROC / f"dataset_final_{cultura}.csv", parse_dates=["data"], index_col="data")["preco_brl"]
        base = prev.query("cultura == @cultura and modelo == 'SARIMAX'")[["cultura", "origem", "data", "real"]]
        linhas.append(base.assign(modelo="Ingênuo", semente=0, previsto=base["origem"].map(preco).values))
    prev = pd.concat([prev, *linhas], ignore_index=True)
    prev["h"] = (prev["data"] - prev["origem"]).dt.days
    assert prev["h"].between(1, HORIZONTE_MAX).all() and prev["previsto"].notna().all()
    return prev


def metricas_ate(prev, h):
    """Métricas por execução usando os dias 1..h; LSTM = média das sementes em cada origem."""
    p = prev[prev["h"] <= h].assign(erro=lambda d: d["real"] - d["previsto"])
    p = p.assign(ape=(p["erro"] / p["real"]).abs() * 100, ae=p["erro"].abs(), se=p["erro"] ** 2)
    por_execucao = p.groupby(["cultura", "modelo", "origem", "semente"]).agg(
        RMSE=("se", lambda s: np.sqrt(s.mean())), MAE=("ae", "mean"), MAPE=("ape", "mean")).reset_index()
    return por_execucao.groupby(["cultura", "modelo", "origem"])[["RMSE", "MAE", "MAPE"]].mean().reset_index()


def resumo_por_horizonte(prev):
    linhas = []
    for h in HORIZONTES:
        por_origem = metricas_ate(prev, h)
        for cultura in CULTURAS:
            o = por_origem.query("cultura == @cultura").pivot(index="origem", columns="modelo", values="RMSE")
            for modelo in MODELOS:
                g = por_origem.query("cultura == @cultura and modelo == @modelo")
                relativo = o[modelo] / o["Ingênuo"]   # RMSE do modelo ÷ RMSE do ingênuo na mesma origem e horizonte
                linhas.append({
                    "cultura": cultura, "modelo": modelo, "horizonte": h,
                    "RMSE_medio": g["RMSE"].mean(), "RMSE_desvio": g["RMSE"].std(),
                    "RMSE_relativo_medio": relativo.mean(), "RMSE_relativo_desvio": relativo.std(),
                    "MAE_medio": g["MAE"].mean(), "MAPE_medio": g["MAPE"].mean(),
                    "origens_LSTM_menor_SARIMAX": int((o["LSTM"] < o["SARIMAX"]).sum()) if modelo == "LSTM" else np.nan,
                    "origens_menor_ingenuo": int((o[modelo] < o["Ingênuo"]).sum()) if modelo != "Ingênuo" else np.nan,
                    "n_origens": len(g),
                })
    return pd.DataFrame(linhas)


def validar(resumo):
    """h = 30 tem de reproduzir resumo_rolling_origin.csv (gerado por rolling_origin.ipynb)."""
    ref = pd.read_csv(ROLLING / "resumo_rolling_origin.csv").set_index(["cultura", "modelo"])["RMSE médio"]
    ok = True
    for _, r in resumo.query("horizonte == 30").iterrows():
        esperado = ref.loc[(r["cultura"], r["modelo"])]
        bate = np.isclose(r["RMSE_medio"], esperado, atol=1e-3)
        ok &= bate
        print(f"  validação h=30 {r['cultura']:<5} {r['modelo']:<8} RMSE {r['RMSE_medio']:9.4f} | resumo_rolling_origin {esperado:9.4f} "
              f"-> {'OK' if bate else 'DIFERENTE'}")
    if not ok:
        sys.exit("Os valores de h = 30 não batem com resumo_rolling_origin.csv; nada foi gravado.")


def curva_rmse(prev):
    """RMSE acumulado até h (média das 6 origens), para h = 1..30."""
    return pd.concat([metricas_ate(prev, h).groupby(["cultura", "modelo"])["RMSE"].mean().rename(h)
                      for h in range(1, HORIZONTE_MAX + 1)], axis=1)


def grafico(curva, arquivo):
    fig, eixos = plt.subplots(1, 2, figsize=(14, 5.2))
    h = np.arange(1, HORIZONTE_MAX + 1)
    for ax, (cultura, unidade) in zip(eixos, CULTURAS.items()):
        for modelo in MODELOS:
            rotulo = "LSTM (média de 5 sementes)" if modelo == "LSTM" else modelo
            ax.plot(h, curva.loc[(cultura, modelo)].values, color=CORES[modelo], ls=ESTILO[modelo], lw=2,
                    marker="o", ms=3, label=rotulo)
        for marca in HORIZONTES:
            ax.axvline(marca, color="gray", ls=":", lw=1)
            ax.text(marca, 1.01, f"{marca} dias", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="gray")
        nota = "\n(SARIMA e SARIMAX praticamente coincidem)" if cultura == "arroz" else ""
        ax.set_title(f"{cultura.capitalize()} — RMSE acumulado até o horizonte h (média das 6 origens){nota}", pad=16)
        ax.set_xlabel("Horizonte de previsão h (dias após a origem)")
        ax.set_ylabel(f"RMSE dos dias 1 a h ({unidade})")
        ax.set_xlim(0.5, HORIZONTE_MAX + 0.5)
        ax.set_ylim(0, None)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = eixos[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(arquivo, dpi=200)
    plt.close(fig)


def fmt(x, casas=2):
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tabela_markdown(resumo):
    partes = []
    for cultura, unidade in CULTURAS.items():
        r = resumo.query("cultura == @cultura").set_index(["modelo", "horizonte"])
        partes.append(f"\n**{cultura.capitalize()}** — RMSE médio nas 6 origens ({unidade.replace('$', chr(92) + '$')}; desvio entre origens entre parênteses)\n")
        partes.append("| Modelo | Até 7 dias | Até 15 dias | Até 30 dias |")
        partes.append("|---|---|---|---|")
        for modelo in MODELOS:
            celulas = [f"{fmt(r.loc[(modelo, h), 'RMSE_medio'])} ({fmt(r.loc[(modelo, h), 'RMSE_desvio'])})" for h in HORIZONTES]
            partes.append(f"| {modelo if modelo != 'LSTM' else 'LSTM (média de 5 sementes)'} | " + " | ".join(celulas) + " |")
        partes.append("| *Origens em que a LSTM bateu o SARIMAX* | " +
                      " | ".join(f"{int(r.loc[('LSTM', h), 'origens_LSTM_menor_SARIMAX'])} de 6" for h in HORIZONTES) + " |")
        for modelo in ["SARIMA", "SARIMAX", "LSTM"]:
            partes.append(f"| *Origens em que {modelo} bateu o Ingênuo* | " +
                          " | ".join(f"{int(r.loc[(modelo, h), 'origens_menor_ingenuo'])} de 6" for h in HORIZONTES) + " |")
    return "\n".join(partes)


def main():
    prev = carregar_previsoes()
    resumo = resumo_por_horizonte(prev)
    validar(resumo)
    resumo.round(4).to_csv(ROLLING / "metricas_por_horizonte.csv", index=False)
    grafico(curva_rmse(prev), ROLLING / "erro_por_horizonte.png")
    print(tabela_markdown(resumo))
    print(f"\nGravados: {ROLLING / 'metricas_por_horizonte.csv'} e {ROLLING / 'erro_por_horizonte.png'}")


if __name__ == "__main__":
    main()
