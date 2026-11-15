"""Avaliação com várias origens de previsão (rolling origin) — versão leve.

Para cada cultura (arroz e trigo) e cada origem T em ORIGENS, todos os modelos são reajustados apenas com os dados
até T e preveem os 30 dias seguintes em horizonte fechado (sem ver nenhum preço do teste):

- SARIMA(1,1,1)(1,0,1)[7]                      — mesma especificação de sarima_<cultura>.ipynb
- SARIMAX(1,1,1)(1,0,1)[7] + exógenas          — arroz: precipitação do dia; trigo: paridade de importação (lag 7)
- LSTM(64) em diferenças, recursiva, 5 sementes — mesma especificação de lstm_<cultura>.ipynb

Saídas (em models/outputs/experimentos/rolling_origin/):
- rolling_origin_previsoes.csv : uma linha por cultura, origem, modelo, semente e dia (real e previsto)
- rolling_origin_execucoes.csv : uma linha por ajuste (tempo, épocas, convergência)

O script retoma de onde parou: ajustes já gravados são pulados. A origem 31/01/2026 é processada primeiro
e precisa reproduzir os resultados oficiais dos notebooks; caso contrário, a execução é interrompida.

Uso (na pasta do TCC):  python models/experimentos/rolling_origin.py
"""
import gc
import os
import time
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.config.experimental.enable_op_determinism()

# --------------------------------------------------------------------------- #
# Configuração
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parents[2]
PROC = BASE_DIR / "data" / "processed"
SAIDA = BASE_DIR / "models" / "outputs"
ROLLING = SAIDA / "experimentos" / "rolling_origin"
ROLLING.mkdir(parents=True, exist_ok=True)
ARQ_PREV = ROLLING / "rolling_origin_previsoes.csv"
ARQ_EXEC = ROLLING / "rolling_origin_execucoes.csv"

# A última origem é a do teste oficial e vem primeiro, para validar a reprodução logo no início
ORIGENS = ["2026-01-31", "2025-03-31", "2025-05-31", "2025-07-31", "2025-09-30", "2025-11-30"]
SEMENTES = [42, 1, 2, 3, 4]
CULTURAS = ["arroz", "trigo"]
HORIZONTE, LOOKBACK = 30, 30
ORDEM, ORDEM_SAZONAL = (1, 1, 1), (1, 0, 1, 7)
ALVO, DELTA = "preco_brl", "delta_preco_brl"
PRECO_LAGS, PRECO_JANELAS = [1, 7, 14, 30], [7, 14, 30]

ORIGEM_OFICIAL = "2026-01-31"
OFICIAL = {   # RMSE oficial na origem 31/01/2026 (notebooks de cada modelo)
    ("arroz", "SARIMA"):  ("metricas_sarima_arroz.csv",  "SARIMA"),
    ("arroz", "SARIMAX"): ("metricas_sarimax_arroz.csv", "SARIMAX"),
    ("trigo", "SARIMA"):  ("metricas_sarima_trigo.csv",  "SARIMA(1,1,1)(1,0,1)[7]"),
    ("trigo", "SARIMAX"): ("metricas_sarimax_trigo.csv", "SARIMAX(1,1,1)(1,0,1)[7] + Paridade (lag 7) (aprimorado)"),
}


def ler(nome):
    return pd.read_csv(PROC / nome, parse_dates=["data"], index_col="data")


def datas_teste(origem):
    return pd.date_range(pd.Timestamp(origem) + pd.Timedelta(days=1), periods=HORIZONTE, freq="D")


def rmse(real, prev):
    return float(np.sqrt(np.mean((np.asarray(real) - np.asarray(prev)) ** 2)))


# --------------------------------------------------------------------------- #
# Dados dos modelos estatísticos (mesmo tratamento dos notebooks SARIMA/SARIMAX)
# --------------------------------------------------------------------------- #
def dados_estatisticos(cultura):
    """Devolve (y, exog do SARIMAX) com frequência diária."""
    if cultura == "arroz":
        arroz = ler("preco_arroz_limpo.csv")
        clima = pd.read_csv(PROC / "dados_climaticos_arroz_limpos.csv", parse_dates=["data"])
        chuva = clima.groupby("data")["precipitacao_mm"].mean()
        dados = arroz[["preco_brl"]].join(chuva, how="left").asfreq("D")
        dados["preco_brl"] = dados["preco_brl"].ffill()
        dados["precipitacao_mm"] = dados["precipitacao_mm"].fillna(0)
        return dados["preco_brl"], dados[["precipitacao_mm"]]

    trigo = ler("dataset_final_trigo.csv")
    dolar = ler("dolar_limpo.csv")
    cbot = ler("cbot_trigo_limpo.csv")
    macro = dolar[["dolar_venda"]].join(cbot["cbot_usd_t"], how="left").asfreq("D").ffill()
    macro["paridade_lag_7"] = (macro["cbot_usd_t"] * macro["dolar_venda"]).shift(7)
    dados = trigo[["preco_brl"]].asfreq("D").join(macro[["paridade_lag_7"]], how="left")
    dados["preco_brl"] = dados["preco_brl"].ffill()
    assert dados.isna().sum().sum() == 0
    return dados["preco_brl"], dados[["paridade_lag_7"]]


def rodar_sarima(y, exog, origem):
    datas = datas_teste(origem)
    ex_tr = exog.loc[:origem] if exog is not None else None
    r = SARIMAX(endog=y.loc[:origem], exog=ex_tr, order=ORDEM, seasonal_order=ORDEM_SAZONAL).fit(disp=False, maxiter=200)
    prev = r.get_forecast(steps=HORIZONTE, exog=exog.loc[datas] if exog is not None else None).predicted_mean
    return y.loc[datas], pd.Series(prev.values, index=datas), {"convergiu": bool(r.mle_retvals["converged"])}


# --------------------------------------------------------------------------- #
# LSTM em diferenças (mesmo pipeline de lstm_<cultura>.ipynb e lstm_sementes.ipynb)
# --------------------------------------------------------------------------- #
def dados_lstm(cultura):
    dados = ler(f"dataset_final_{cultura}.csv").sort_index().asfreq("D")
    dados[DELTA] = dados[ALVO] - dados["preco_brl_lag_1"]
    return dados, [c for c in dados.columns if c != ALVO]


def criar_janelas(X, y, lookback):
    Xs, ys, idx = [], [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i - lookback:i]); ys.append(y[i]); idx.append(i)
    return np.array(Xs), np.array(ys), np.array(idx)


def preparar_lstm(dados, features, origem):
    datas = datas_teste(origem)
    treino = dados.loc[:origem]
    escala_X = MinMaxScaler(feature_range=(0, 1)).fit(treino[features])
    escala_y = MinMaxScaler(feature_range=(0, 1)).fit(treino[[DELTA]])
    X_esc = escala_X.transform(dados.loc[:datas[-1], features])
    y_esc = escala_y.transform(dados.loc[:datas[-1], [DELTA]]).ravel()
    X_seq, y_seq, idx = criar_janelas(X_esc, y_esc, LOOKBACK)
    eh_treino = idx < len(treino)
    return {"dados": dados, "features": features, "datas": datas,
            "escala_X": escala_X, "escala_y": escala_y, "X_tr": X_seq[eh_treino], "y_tr": y_seq[eh_treino]}


def atualizar_derivadas(df, data):
    pr = df[ALVO]
    pos = df.index.get_loc(data)
    df.at[data, "preco_usd"] = pr.iloc[pos] / df.at[data, "dolar_venda"]
    df.at[data, DELTA] = pr.iloc[pos] - pr.iloc[pos - 1]
    for k in PRECO_LAGS:
        df.at[data, f"preco_brl_lag_{k}"] = pr.iloc[pos - k]
    for w in PRECO_JANELAS:
        janela = pr.iloc[pos - w + 1:pos + 1]
        df.at[data, f"preco_brl_ma_{w}"] = janela.mean()
        df.at[data, f"preco_brl_std_{w}"] = janela.std()


def rodar_lstm(p, semente):
    keras.backend.clear_session()
    keras.utils.set_random_seed(semente)
    modelo = keras.Sequential([
        layers.Input(shape=(LOOKBACK, len(p["features"]))),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(1),
    ])
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    hist = modelo.fit(p["X_tr"], p["y_tr"], epochs=200, batch_size=32, validation_split=0.1,
                      shuffle=True, callbacks=[parada], verbose=0).history

    datas = p["datas"]
    df = p["dados"].loc[:datas[-1]].copy()
    real = df.loc[datas, ALVO].copy()
    df.loc[datas, ALVO] = np.nan
    for d in datas:
        janela = df.loc[d - pd.Timedelta(days=LOOKBACK):d - pd.Timedelta(days=1), p["features"]]
        x = p["escala_X"].transform(janela)[np.newaxis]
        delta_hat = float(p["escala_y"].inverse_transform(modelo.predict(x, verbose=0))[0, 0])
        df.at[d, ALVO] = df.at[d - pd.Timedelta(days=1), ALVO] + delta_hat
        atualizar_derivadas(df, d)
    prev = df.loc[datas, ALVO].astype(float)

    info = {"epocas": len(hist["loss"]), "melhor_epoca": int(np.argmin(hist["val_loss"])) + 1}
    del modelo
    keras.backend.clear_session()
    gc.collect()
    return real, prev, info


# --------------------------------------------------------------------------- #
# Checkpoint
# --------------------------------------------------------------------------- #
def ja_feitos():
    if not ARQ_EXEC.exists():
        return set()
    e = pd.read_csv(ARQ_EXEC)
    return set(zip(e["cultura"], e["origem"], e["modelo"], e["semente"]))


def gravar(cultura, origem, modelo, semente, real, prev, segundos, info):
    prev_df = pd.DataFrame({"cultura": cultura, "origem": origem, "modelo": modelo, "semente": semente,
                            "data": real.index.strftime("%Y-%m-%d"), "real": real.values, "previsto": prev.values})
    prev_df.round(4).to_csv(ARQ_PREV, mode="a", header=not ARQ_PREV.exists(), index=False)
    exec_df = pd.DataFrame([{"cultura": cultura, "origem": origem, "modelo": modelo, "semente": semente,
                             "rmse": round(rmse(real, prev), 4), "segundos": round(segundos, 1),
                             "epocas": info.get("epocas"), "melhor_epoca": info.get("melhor_epoca"),
                             "convergiu": info.get("convergiu")}])
    exec_df.to_csv(ARQ_EXEC, mode="a", header=not ARQ_EXEC.exists(), index=False)


def conferir_oficial(cultura, modelo, semente, valor):
    """Na origem oficial, o RMSE tem de bater com o dos notebooks."""
    if modelo == "LSTM":
        s = pd.read_csv(SAIDA / "metricas_lstm_sementes.csv")
        esperado = s.query("cultura == @cultura and semente == @semente")["RMSE"].iloc[0]
    else:
        arq, nome = OFICIAL[(cultura, modelo)]
        esperado = pd.read_csv(SAIDA / arq).set_index("modelo").loc[nome, "RMSE"]
    ok = np.isclose(valor, esperado, atol=1e-3)
    print(f"      reprodução da origem oficial: {valor:.4f} vs. {esperado:.4f} -> {'OK' if ok else 'DIFERENTE'}", flush=True)
    if not ok:
        raise SystemExit(f"{cultura}/{modelo}/semente {semente} não reproduz o resultado oficial; execução interrompida.")


def main():
    feitos = ja_feitos()
    total = len(ORIGENS) * len(CULTURAS) * (2 + len(SEMENTES))
    print(f"{len(feitos)}/{total} ajustes já gravados em {ARQ_EXEC.name}", flush=True)
    inicio = time.time()

    estat = {c: dados_estatisticos(c) for c in CULTURAS}
    lstm_dados = {c: dados_lstm(c) for c in CULTURAS}

    for origem in ORIGENS:
        for cultura in CULTURAS:
            y, exog = estat[cultura]
            tarefas = [("SARIMA", 0), ("SARIMAX", 0)] + [("LSTM", s) for s in SEMENTES]
            p = None
            for modelo, semente in tarefas:
                if (cultura, origem, modelo, semente) in feitos:
                    continue
                t0 = time.time()
                if modelo == "SARIMA":
                    real, prev, info = rodar_sarima(y, None, origem)
                elif modelo == "SARIMAX":
                    real, prev, info = rodar_sarima(y, exog, origem)
                else:
                    if p is None:
                        p = preparar_lstm(*lstm_dados[cultura], origem)
                    real, prev, info = rodar_lstm(p, semente)
                seg = time.time() - t0
                gravar(cultura, origem, modelo, semente, real, prev, seg, info)
                feitos.add((cultura, origem, modelo, semente))
                print(f"[{len(feitos):>2}/{total}] {origem} {cultura:<5} {modelo:<7} semente {semente:>2}: "
                      f"RMSE = {rmse(real, prev):8.4f} | {seg:5.0f}s", flush=True)
                if origem == ORIGEM_OFICIAL:
                    conferir_oficial(cultura, modelo, semente, rmse(real, prev))

    print(f"\nConcluído em {(time.time() - inicio) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
