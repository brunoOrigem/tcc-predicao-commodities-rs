"""Resumo, tabelas e gráficos dos experimentos da LSTM (models/experimentos/experimentos_lstm.py).

Uso (na pasta do TCC):  python models/experimentos/experimentos_resumo.py --etapa 1   (ou 2, 3)

Lê os resultados de cada etapa (consolidado etapa<N>_sementes.csv + CSVs parciais, se houver) e grava,
em models/outputs/experimentos/etapa<N>/:
- etapa<N>_sementes.csv         uma linha por cultura/config/semente
- etapa<N>_trajetorias.csv      previsões diárias de cada semente
- etapa<N>_resumo.csv           média ± desvio, ensemble, sementes < SARIMAX e < ingênuo
- etapa<N>_trajetorias_<cultura>.png e etapa<N>_rmse_boxplot.png   (Etapa 3: etapa3_direta_vs_recursiva.png)
As tabelas em markdown são impressas na tela (o texto final está em relatorio_experimentos_lstm.md).
"""
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

BASE = Path(__file__).resolve().parents[2]
SAIDA = BASE / "models" / "outputs"                 # resultados oficiais (somente leitura)
PASTA_EXP = SAIDA / "experimentos"
ROLLING = PASTA_EXP / "rolling_origin"
PROC = BASE / "data" / "processed"
CULTURAS = {"arroz": "R$/saca", "trigo": "R$/t"}
FIM_TREINO = pd.Timestamp("2026-01-31")
HORIZONTE = 30
SEMENTES_5 = [42, 1, 2, 3, 4]

REF_ARQ = {
    "arroz": {"SARIMA": ("metricas_sarima_arroz.csv", "SARIMA"), "SARIMAX": ("metricas_sarimax_arroz.csv", "SARIMAX")},
    "trigo": {"SARIMA": ("metricas_sarima_trigo.csv", "SARIMA(1,1,1)(1,0,1)[7]"),
              "SARIMAX": ("metricas_sarimax_trigo.csv", "SARIMAX(1,1,1)(1,0,1)[7] + Paridade (lag 7) (aprimorado)")},
}
DESCRICAO = {
    "A": "A — LSTM(64) + Dropout 0,2 (atual)",
    "B": "B — LSTM(64) + LSTM(32), Dropout 0,2",
    "C": "C — LSTM(64), sem Dropout",
    "D": "D — LSTM(64) + LSTM(32), sem Dropout",
    "A (5 sementes)": "A — variáveis atuais (5 sementes)",
    "A_recortado": "A recortado — variáveis atuais, período sem o 1º ano",
    "todas": "Todas as variáveis novas",
    "a": "a — dia da semana",
    "b": "b — StandardScaler no alvo",
    "c": "c — paridade (lag 7 e 14)",
    "d": "d — sazonais (ano anterior)",
}


# --------------------------------------------------------------------------- #
def serie(cultura):
    return pd.read_csv(PROC / f"dataset_final_{cultura}.csv", parse_dates=["data"], index_col="data")["preco_brl"].asfreq("D")


def referencias(cultura):
    """SARIMA, SARIMAX (CSVs oficiais) e ingênuo (último preço do treino repetido 30 dias)."""
    refs = {}
    for nome, (arq, linha) in REF_ARQ[cultura].items():
        r = pd.read_csv(SAIDA / arq).set_index("modelo").loc[linha]
        refs[nome] = {"RMSE": r["RMSE"], "MAE": r["MAE"], "MAPE": r["MAPE"]}
    s = serie(cultura)
    datas = pd.date_range(FIM_TREINO + pd.Timedelta(days=1), periods=HORIZONTE, freq="D")
    real, P_T = s.loc[datas].values, s.loc[FIM_TREINO]
    erro = real - P_T
    refs["Ingênuo"] = {"RMSE": np.sqrt(np.mean(erro ** 2)), "MAE": np.mean(np.abs(erro)), "MAPE": np.mean(np.abs(erro / real)) * 100}
    return refs


def trajetoria_sarimax(cultura):
    """Previsão do SARIMAX a partir de 31/01/2026 (gravada pelo rolling_origin.py, que reproduz o notebook)."""
    arq = ROLLING / "rolling_origin_previsoes.csv"
    if not arq.exists():
        return None
    r = pd.read_csv(arq, parse_dates=["data"]).query("cultura == @cultura and origem == '2026-01-31' and modelo == 'SARIMAX'")
    return r.set_index("data")["previsto"] if len(r) else None


def config_A_existente(sementes=None):
    """Configuração A (atual) já avaliada em lstm_sementes.ipynb: métricas + trajetórias, no formato das etapas."""
    m = pd.read_csv(SAIDA / "metricas_lstm_sementes.csv")
    linhas, trajs = [], []
    for cultura in CULTURAS:
        t = pd.read_csv(SAIDA / f"previsoes_lstm_sementes_{cultura}.csv", parse_dates=["data"])
        P_T = serie(cultura).loc[FIM_TREINO]
        for _, r in m.query("cultura == @cultura").iterrows():
            s = int(r["semente"])
            if sementes is not None and s not in sementes:
                continue
            prev = t[f"semente_{s}"].values
            deltas = np.diff(np.concatenate([[P_T], prev]))
            linhas.append({"etapa": 1, "cultura": cultura, "config": "A", "semente": s, "RMSE": r["RMSE"], "MAE": r["MAE"],
                           "MAPE": r["MAPE"], "inclinacao_dia": (prev[-1] - P_T) / HORIZONTE,
                           "desvio_delta_prev": deltas.std(ddof=1), "epocas": r["epocas"], "melhor_epoca": r["melhor_epoca"],
                           "tempo_treino_s": np.nan, "tempo_total_s": np.nan, "n_features": 37})
            trajs.append(pd.DataFrame({"cultura": cultura, "config": "A", "semente": s, "data": t["data"],
                                       "real": t["real"], "previsto": prev}))
    return pd.DataFrame(linhas), pd.concat(trajs, ignore_index=True)


def ler_parciais(etapa):
    """Consolidado da etapa (se existir) + parciais por cultura (se existirem)."""
    pasta = PASTA_EXP / f"etapa{etapa}"
    met, traj = [], []
    if (pasta / f"etapa{etapa}_sementes.csv").exists():
        met.append(pd.read_csv(pasta / f"etapa{etapa}_sementes.csv"))
        traj.append(pd.read_csv(pasta / f"etapa{etapa}_trajetorias.csv", parse_dates=["data"]))
    for cultura in CULTURAS:
        a, b = pasta / f"etapa{etapa}_parcial_{cultura}.csv", pasta / f"etapa{etapa}_trajetorias_parcial_{cultura}.csv"
        if a.exists():
            met.append(pd.read_csv(a)); traj.append(pd.read_csv(b, parse_dates=["data"]))
    if not met:
        raise SystemExit(f"Nenhum resultado da etapa {etapa} encontrado.")
    # Execuções repetidas (mesma cultura/config/semente) são idênticas pelo determinismo: mantém uma
    met = pd.concat(met, ignore_index=True).drop_duplicates(["cultura", "config", "semente"])
    traj = pd.concat(traj, ignore_index=True).drop_duplicates(["cultura", "config", "semente", "data"])
    return met, traj


# --------------------------------------------------------------------------- #
def resumir(met, traj):
    linhas = []
    for (cultura, config), g in met.groupby(["cultura", "config"], sort=False):
        refs = referencias(cultura)
        t = traj.query("cultura == @cultura and config == @config")
        ens = t.groupby("data")[["real", "previsto"]].mean()
        linhas.append({
            "cultura": cultura, "config": config, "n_sementes": len(g),
            "RMSE_media": g["RMSE"].mean(), "RMSE_desvio": g["RMSE"].std(),
            "MAE_media": g["MAE"].mean(), "MAE_desvio": g["MAE"].std(),
            "MAPE_media": g["MAPE"].mean(), "MAPE_desvio": g["MAPE"].std(),
            "RMSE_ensemble": np.sqrt(np.mean((ens["real"] - ens["previsto"]) ** 2)),
            "desvio_delta_prev_medio": g["desvio_delta_prev"].mean(),
            "inclinacao_media": g["inclinacao_dia"].mean(), "inclinacao_desvio": g["inclinacao_dia"].std(),
            "epocas_media": g["epocas"].mean(), "tempo_treino_medio_s": g["tempo_treino_s"].mean(),
            "sementes_menor_SARIMAX": int((g["RMSE"] < refs["SARIMAX"]["RMSE"]).sum()),
            "sementes_menor_ingenuo": int((g["RMSE"] < refs["Ingênuo"]["RMSE"]).sum()),
        })
    return pd.DataFrame(linhas)


def fmt(x, casas=2):
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tabelas_md(resumo, titulo):
    partes = [f"## {titulo}\n"]
    for cultura, unidade in CULTURAS.items():
        r = resumo.query("cultura == @cultura")
        if r.empty:
            continue
        casas = 3 if cultura == "arroz" else 2
        unid = unidade.replace("$", "\\$")
        partes.append(f"\n### {cultura.capitalize()} ({unid})\n")
        partes.append("| Configuração | RMSE (média ± desvio) | MAPE médio | RMSE do ensemble | Desvio da variação diária prevista | "
                      "Sementes < SARIMAX | Sementes < ingênuo |")
        partes.append("|---|---|---|---|---|---|---|")
        for _, x in r.iterrows():
            partes.append(f"| {DESCRICAO.get(x['config'], x['config'])} | {fmt(x['RMSE_media'], casas)} ± {fmt(x['RMSE_desvio'], casas)} | "
                          f"{fmt(x['MAPE_media'])}% | {fmt(x['RMSE_ensemble'], casas)} | {fmt(x['desvio_delta_prev_medio'], 4)} | "
                          f"{x['sementes_menor_SARIMAX']}/{x['n_sementes']} | {x['sementes_menor_ingenuo']}/{x['n_sementes']} |")
        for nome, v in referencias(cultura).items():
            partes.append(f"| *{nome} (referência)* | {fmt(v['RMSE'], casas)} | {fmt(v['MAPE'])}% | — | — | — | — |")
    return "\n".join(partes) + "\n"


# --------------------------------------------------------------------------- #
def grafico_trajetorias(traj, met, configs, cultura, arquivo, titulo):
    unidade = CULTURAS[cultura]
    s = serie(cultura)
    contexto = s.loc[FIM_TREINO - pd.Timedelta(days=60):FIM_TREINO]
    sarimax = trajetoria_sarimax(cultura)
    n = len(configs)
    ncol = 2 if n > 1 else 1
    nlin = int(np.ceil(n / ncol))
    fig, eixos = plt.subplots(nlin, ncol, figsize=(7 * ncol, 4.2 * nlin), squeeze=False)
    for ax, config in zip(eixos.ravel(), configs):
        t = traj.query("cultura == @cultura and config == @config")
        ax.plot(contexto, color="#52514e", lw=1.3, label="Real — treino (últimos 60 dias)")
        real = t.drop_duplicates("data").set_index("data")["real"]
        ax.plot(real, color="#2a78d6", lw=2.2, label="Real — teste")
        for i, (sem, g) in enumerate(t.groupby("semente")):
            ax.plot(g["data"], g["previsto"], color="#eb6834", lw=0.8, alpha=0.45, label="LSTM — uma linha por semente" if i == 0 else None)
        ens = t.groupby("data")["previsto"].mean()
        ax.plot(ens, color="#eb6834", lw=2.2, ls="--", label="LSTM — ensemble (média das sementes)")
        if sarimax is not None:
            ax.plot(sarimax, color="#1a9e77", lw=1.6, ls="-.", label="SARIMAX")
        ax.axvline(FIM_TREINO, color="gray", ls=":", lw=1)
        g = met.query("cultura == @cultura and config == @config")["RMSE"]
        rmse_ens = np.sqrt(np.mean((real.values - ens.reindex(real.index).values) ** 2))
        ax.set_title(f"{DESCRICAO.get(config, config)}\nRMSE {g.mean():.2f} ± {g.std():.2f} | ensemble {rmse_ens:.2f}", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.tick_params(labelsize=8)
        ax.set_ylabel(f"Preço ({unidade})", fontsize=9)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in eixos.ravel()[n:]:
        ax.axis("off")
    handles, labels = eixos[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(titulo, fontsize=12)
    plt.tight_layout(rect=(0, 0.06, 1, 0.96))
    plt.savefig(arquivo, dpi=200)
    plt.close(fig)


def grafico_boxplot(met, ordem, arquivo, titulo):
    fig, eixos = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, (cultura, unidade) in zip(eixos, CULTURAS.items()):
        m = met.query("cultura == @cultura")
        o = [c for c in ordem if c in m["config"].unique()]
        rot = {c: DESCRICAO.get(c, c).split(" — ")[0] for c in o}
        m = m.assign(rotulo=m["config"].map(rot))
        sns.boxplot(data=m, x="rotulo", y="RMSE", order=[rot[c] for c in o], color="#f3d2c4", showfliers=False, width=0.5, ax=ax)
        sns.stripplot(data=m, x="rotulo", y="RMSE", order=[rot[c] for c in o], color="#eb6834", size=5, jitter=0.12, ax=ax)
        refs = referencias(cultura)
        ax.axhline(refs["SARIMAX"]["RMSE"], color="#1a9e77", lw=1.8, label=f"SARIMAX = {refs['SARIMAX']['RMSE']:.2f}")
        ax.axhline(refs["Ingênuo"]["RMSE"], color="#9a9893", lw=1.4, ls="--", label=f"Ingênuo = {refs['Ingênuo']['RMSE']:.2f}")
        ax.set_title(f"{cultura.capitalize()} — RMSE por configuração (cada ponto = 1 semente)")
        ax.set_xlabel("")
        ax.set_ylabel(f"RMSE ({unidade})")
        ax.set_ylim(0, None)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(alpha=0.3, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(titulo, fontsize=12)
    plt.tight_layout()
    plt.savefig(arquivo, dpi=200)
    plt.close(fig)


def grafico_direta(traj_dir, traj_rec, rotulos, arquivo):
    fig, eixos = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (cultura, unidade) in zip(eixos, CULTURAS.items()):
        s = serie(cultura)
        ax.plot(s.loc[FIM_TREINO - pd.Timedelta(days=60):FIM_TREINO], color="#52514e", lw=1.3, label="Real — treino")
        td = traj_dir.query("cultura == @cultura")
        real = td.drop_duplicates("data").set_index("data")["real"]
        ax.plot(real, color="#2a78d6", lw=2.2, label="Real — teste")
        for nome, t, cor, ls in [(f"Recursiva — {rotulos[cultura][0]}", traj_rec.query("cultura == @cultura"), "#eb6834", "--"),
                                 (f"Direta (Dense 30) — {rotulos[cultura][1]}", td, "#7a3cc8", "-")]:
            for sem, g in t.groupby("semente"):
                ax.plot(g["data"], g["previsto"], color=cor, lw=0.6, alpha=0.3)
            ens = t.groupby("data")["previsto"].mean()
            r = np.sqrt(np.mean((real.values - ens.reindex(real.index).values) ** 2))
            ax.plot(ens, color=cor, lw=2.2, ls=ls, label=f"Ensemble {nome} — RMSE {r:.2f}")
        sar = trajetoria_sarimax(cultura)
        if sar is not None:
            ref = referencias(cultura)["SARIMAX"]["RMSE"]
            ax.plot(sar, color="#1a9e77", lw=1.8, ls="-.", label=f"SARIMAX — RMSE {ref:.2f}")
        ax.axvline(FIM_TREINO, color="gray", ls=":", lw=1)
        ax.set_title(f"{cultura.capitalize()} — previsão direta vs. recursiva (linhas finas = sementes)")
        ax.set_ylabel(f"Preço ({unidade})")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(arquivo, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", type=int, required=True, choices=[1, 2, 3])
    etapa = ap.parse_args().etapa
    met, traj = ler_parciais(etapa)
    pasta = PASTA_EXP / f"etapa{etapa}"
    pasta.mkdir(parents=True, exist_ok=True)

    if etapa == 1:
        a_met, a_traj = config_A_existente()
        met, traj = pd.concat([a_met, met], ignore_index=True), pd.concat([a_traj, traj], ignore_index=True)
        ordem = ["A", "B", "C", "D"]
    elif etapa == 2:
        a_met, a_traj = config_A_existente(SEMENTES_5)
        a_met["config"], a_traj["config"] = "A (5 sementes)", "A (5 sementes)"
        met, traj = pd.concat([a_met, met], ignore_index=True), pd.concat([a_traj, traj], ignore_index=True)
        ordem = ["A (5 sementes)", "a", "b", "c", "A_recortado", "d", "todas"]
    else:
        ordem = sorted(met["config"].unique())

    # O consolidado já contém a configuração A reaproveitada: remove a cópia
    met = met.drop_duplicates(["cultura", "config", "semente"])
    traj = traj.drop_duplicates(["cultura", "config", "semente", "data"])
    met = met.sort_values(["cultura", "config", "semente"], key=lambda c: c.map({k: i for i, k in enumerate(ordem)}) if c.name == "config" else c)
    met.to_csv(pasta / f"etapa{etapa}_sementes.csv", index=False)
    traj.to_csv(pasta / f"etapa{etapa}_trajetorias.csv", index=False)
    resumo = resumir(met, traj)
    resumo["ordem"] = resumo["config"].map({k: i for i, k in enumerate(ordem)})
    resumo = resumo.sort_values(["cultura", "ordem"]).drop(columns="ordem")
    resumo.round(4).to_csv(pasta / f"etapa{etapa}_resumo.csv", index=False)

    titulos = {1: "Etapa 1 — Ablação da arquitetura (10 sementes)", 2: "Etapa 2 — Novas variáveis de entrada (configuração A, 5 sementes)",
               3: "Etapa 3 — Previsão direta dos 30 dias (10 sementes)"}
    print(tabelas_md(resumo, titulos[etapa]))

    if etapa in (1, 2):
        for cultura in CULTURAS:
            configs = [c for c in ordem if c in met.query("cultura == @cultura")["config"].unique()]
            grafico_trajetorias(traj, met, configs, cultura, pasta / f"etapa{etapa}_trajetorias_{cultura}.png",
                                f"{titulos[etapa]} — {cultura} — previsão de 30 dias a partir de 31/01/2026")
        grafico_boxplot(met, ordem, pasta / f"etapa{etapa}_rmse_boxplot.png", titulos[etapa])
    else:
        # Recursiva de referência: mesmo conjunto de variáveis da direta (Etapa 2, 5 sementes) ou A (Etapa 1, 10 sementes)
        rec, rotulos = [], {}
        for cultura in CULTURAS:
            cfg = met.query("cultura == @cultura")["config"].iloc[0].removeprefix("direta_")
            if cfg == "A":
                _, t = config_A_existente()
                t = t.query("cultura == @cultura")
            else:
                t = pd.read_csv(PASTA_EXP / "etapa2" / "etapa2_trajetorias.csv", parse_dates=["data"]).query("cultura == @cultura and config == @cfg")
            rec.append(t)
            rotulos[cultura] = (f"{cfg} ({t['semente'].nunique()} sementes)", f"{cfg} ({met.query('cultura == @cultura')['semente'].nunique()} sementes)")
        grafico_direta(traj, pd.concat(rec), rotulos, pasta / "etapa3_direta_vs_recursiva.png")

    print(resumo.round(3).to_string(index=False))
    print(f"\nArquivos da etapa {etapa} gravados em {pasta}")


if __name__ == "__main__":
    main()
