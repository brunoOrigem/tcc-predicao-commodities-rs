"""Experimentos com a LSTM em diferenças — previsão de 30 dias a partir de 31/01/2026 (horizonte fechado).

Etapa 1 — ablação da arquitetura (A atual, B empilhada, C sem dropout, D empilhada sem dropout), 10 sementes
Etapa 2 — novas variáveis de entrada sobre a configuração A, 5 sementes
Etapa 3 — previsão direta dos 30 dias (Dense(30)), 10 sementes, com o melhor conjunto de variáveis da Etapa 2

O pipeline reproduz exatamente o de lstm_<cultura>.ipynb / lstm_sementes.ipynb (37 variáveis, LOOKBACK = 30,
MinMaxScaler ajustado só no treino, Adam(0,001), MSE, 200 épocas, lote 32, validation_split = 0,1,
EarlyStopping(patience=15, restore_best_weights=True), previsão recursiva com atualizar_derivadas);
cada configuração muda apenas o que está descrito em CONFIGS.

Resultados gravados após cada treino em models/outputs/experimentos/etapa<N>/etapa<N>_parcial_<cultura>.csv
(métricas) e etapa<N>_trajetorias_parcial_<cultura>.csv (previsões diárias). Combinações já gravadas — nos
parciais ou no consolidado etapa<N>_sementes.csv — são puladas.

Uso (na pasta do TCC):
    python models/experimentos/experimentos_lstm.py --validar --cultura arroz
    python models/experimentos/experimentos_lstm.py --etapa 1 --cultura trigo [--configs B C] [--sementes 42 1 2]
"""
import argparse
import gc
import os
import random
import sys
import time
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# --------------------------------------------------------------------------- #
# Configuração geral
# --------------------------------------------------------------------------- #
BASE = Path(__file__).resolve().parents[2]
PROC = BASE / "data" / "processed"
SAIDA = BASE / "models" / "outputs"                 # resultados oficiais (somente leitura)
PASTA_EXP = SAIDA / "experimentos"                 # saídas dos experimentos: etapa1/, etapa2/, etapa3/

FIM_TREINO = pd.Timestamp("2026-01-31")
HORIZONTE, LOOKBACK = 30, 30
ALVO, DELTA = "preco_brl", "delta_preco_brl"
PRECO_LAGS, PRECO_JANELAS = [1, 7, 14, 30], [7, 14, 30]

SEMENTES_10 = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
SEMENTES_5 = [42, 1, 2, 3, 4]
RMSE_OFICIAL_42 = {"arroz": 0.3435, "trigo": 6.9026}

# Variáveis novas da Etapa 2
DOW = ["dow_sin", "dow_cos", "fim_semana"]
PARIDADE = ["paridade_lag_7", "paridade_lag_14"]
SAZONAL = ["delta_sazonal", "var_ano_anterior", "preco_vs_ano_anterior"]

# Cada configuração: arquitetura, variáveis extras, scaler do alvo, recorte do período, tipo de previsão
CONFIGS = {
    # Etapa 1 — arquitetura (variáveis atuais)
    "A": {"arq": "A"},
    "B": {"arq": "B"},
    "C": {"arq": "C"},
    "D": {"arq": "D"},
    # Etapa 2 — variáveis (arquitetura A); "todas" e "d" exigem o período recortado (≈ 1 ano e 1 mês a menos)
    "todas":       {"arq": "A", "extras": "todas", "escala_y": "standard", "recorte": True},
    "A_recortado": {"arq": "A", "recorte": True},
    "a":           {"arq": "A", "extras": DOW},
    "d":           {"arq": "A", "extras": SAZONAL, "recorte": True},
    "c":           {"arq": "A", "extras": PARIDADE},
    "b":           {"arq": "A", "escala_y": "standard"},
}
ETAPA2_ORDEM = {"arroz": ["todas", "A_recortado", "a", "d", "b"],
                "trigo": ["todas", "A_recortado", "a", "d", "c", "b"]}


def extras_de(cfg, cultura):
    ex = cfg.get("extras", [])
    if ex == "todas":
        ex = DOW + SAZONAL + (PARIDADE if cultura == "trigo" else [])
    return list(ex)


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
def ler(nome):
    return pd.read_csv(PROC / nome, parse_dates=["data"], index_col="data")


def carregar(cultura, extras, recorte):
    """Dataset diário com DELTA e as variáveis extras pedidas. Nenhuma estatística usa o período de teste."""
    dados = ler(f"dataset_final_{cultura}.csv").sort_index().asfreq("D")
    dados[DELTA] = dados[ALVO] - dados["preco_brl_lag_1"]
    base_features = [c for c in dados.columns if c != ALVO]   # 36 originais + DELTA, na ordem dos notebooks

    if any(v in extras for v in DOW):
        dia = dados.index.dayofweek   # segunda = 0 ... domingo = 6
        dados["dow_sin"] = np.sin(2 * np.pi * dia / 7)
        dados["dow_cos"] = np.cos(2 * np.pi * dia / 7)
        dados["fim_semana"] = (dia >= 5).astype(float)

    if any(v in extras for v in PARIDADE):
        # Igual ao sarimax_trigo.ipynb: dólar e CBOT completos, alinhados por data, forward fill, depois shift(k)
        dolar, cbot = ler("dolar_limpo.csv"), ler("cbot_trigo_limpo.csv")
        macro = dolar[["dolar_venda"]].join(cbot["cbot_usd_t"], how="left").asfreq("D").ffill()
        paridade = macro["cbot_usd_t"] * macro["dolar_venda"]
        for k in (7, 14):
            dados[f"paridade_lag_{k}"] = paridade.shift(k).reindex(dados.index)

    if any(v in extras for v in SAZONAL):
        # delta_sazonal: média de DELTA por dia do ano, SÓ com o treino, suavizada (média móvel centrada de 15 dias, circular)
        treino = dados.loc[:FIM_TREINO]
        perfil = treino[DELTA].groupby(treino.index.dayofyear).mean().reindex(range(1, 367))
        perfil = perfil.interpolate(limit_direction="both")
        estendido = pd.concat([perfil.iloc[-7:], perfil, perfil.iloc[:7]])   # circular entre o fim e o início do ano
        suave = estendido.rolling(15, center=True).mean().iloc[7:-7]
        dados["delta_sazonal"] = suave.reindex(dados.index.dayofyear).values
        # Mesma janela de 30 dias do ano anterior (só usa preços de ≥ 365 dias atrás)
        dados["var_ano_anterior"] = dados[ALVO].shift(365) / dados[ALVO].shift(395) - 1
        # Preço da véspera vs. 1 ano antes (recalculada na recursão com o preço previsto)
        dados["preco_vs_ano_anterior"] = dados[ALVO].shift(1) / dados[ALVO].shift(365) - 1

    if recorte:
        # Primeira data em que todas as variáveis sazonais existem (≈ 1 ano e 1 mês após o início da série)
        inicio = (dados[ALVO].shift(395)).first_valid_index()
        dados = dados.loc[inicio:]

    features = base_features + [v for v in extras if v not in base_features]
    assert not dados.loc[:FIM_TREINO + pd.Timedelta(days=HORIZONTE), features].isna().any().any(), "valores ausentes"
    return dados, features


def criar_janelas(X, y, lookback):
    Xs, ys, idx = [], [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i - lookback:i]); ys.append(y[i]); idx.append(i)
    return np.array(Xs), np.array(ys), np.array(idx)


def preparar(cultura, cfg, direta=False):
    extras = extras_de(cfg, cultura)
    dados, features = carregar(cultura, extras, cfg.get("recorte", False))
    datas = pd.date_range(FIM_TREINO + pd.Timedelta(days=1), periods=HORIZONTE, freq="D")
    treino = dados.loc[:FIM_TREINO]
    escala_X = MinMaxScaler(feature_range=(0, 1)).fit(treino[features])
    escala_y = (StandardScaler() if cfg.get("escala_y") == "standard" else MinMaxScaler(feature_range=(0, 1))).fit(treino[[DELTA]])
    fim = datas[-1]
    X_esc = escala_X.transform(dados.loc[:fim, features])
    y_esc = escala_y.transform(dados.loc[:fim, [DELTA]]).ravel()
    p = {"dados": dados, "features": features, "datas": datas, "treino": treino,
         "escala_X": escala_X, "escala_y": escala_y, "P_T": float(treino[ALVO].iloc[-1])}

    if not direta:
        X_seq, y_seq, idx = criar_janelas(X_esc, y_esc, LOOKBACK)
        eh_treino = idx < len(treino)
        p.update(X_tr=X_seq[eh_treino], y_tr=y_seq[eh_treino])
    else:
        # Janela que termina em t -> vetor de DELTA de t+1 a t+30; só amostras com os 30 alvos dentro do treino
        n = len(treino)
        Xs, Ys = [], []
        for t in range(LOOKBACK - 1, n - HORIZONTE):
            Xs.append(X_esc[t - LOOKBACK + 1:t + 1]); Ys.append(y_esc[t + 1:t + 1 + HORIZONTE])
        p.update(X_tr=np.array(Xs), y_tr=np.array(Ys),
                 X_prev=X_esc[n - LOOKBACK:n][np.newaxis])   # janela de 02/01 a 31/01/2026 (só dados conhecidos)
    return p


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def fixar_semente(semente):
    # random, NumPy e TensorFlow (keras.utils.set_random_seed fixa os três, como em lstm_sementes.ipynb) + determinismo
    random.seed(semente)
    np.random.seed(semente)
    tf.random.set_seed(semente)
    keras.utils.set_random_seed(semente)
    tf.config.experimental.enable_op_determinism()


def construir(arq, n_vars, saidas=1):
    entrada = [layers.Input(shape=(LOOKBACK, n_vars))]
    if arq == "A":
        corpo = [layers.LSTM(64, return_sequences=False), layers.Dropout(0.2)]
    elif arq == "B":
        corpo = [layers.LSTM(64, return_sequences=True), layers.Dropout(0.2), layers.LSTM(32), layers.Dropout(0.2)]
    elif arq == "C":
        corpo = [layers.LSTM(64, return_sequences=False), layers.Dropout(0.0)]
    elif arq == "D":
        corpo = [layers.LSTM(64, return_sequences=True), layers.Dropout(0.0), layers.LSTM(32), layers.Dropout(0.0)]
    else:
        raise ValueError(arq)
    modelo = keras.Sequential(entrada + corpo + [layers.Dense(saidas)])
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return modelo


def treinar(p, arq, semente, saidas=1):
    keras.backend.clear_session()
    fixar_semente(semente)
    modelo = construir(arq, len(p["features"]), saidas)
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    hist = modelo.fit(p["X_tr"], p["y_tr"], epochs=200, batch_size=32, validation_split=0.1,
                      shuffle=True, callbacks=[parada], verbose=0).history
    return modelo, len(hist["loss"]), int(np.argmin(hist["val_loss"])) + 1


def atualizar_derivadas(df, data, features):
    """Recalcula, na linha `data`, as variáveis que dependem do preço (com o preço previsto já gravado em df)."""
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
    if "preco_vs_ano_anterior" in features:
        df.at[data, "preco_vs_ano_anterior"] = pr.iloc[pos - 1] / pr.iloc[pos - 365] - 1


def prever_recursivo(modelo, p):
    datas, feats = p["datas"], p["features"]
    df = p["dados"].loc[:datas[-1]].copy()
    df.loc[datas, ALVO] = np.nan                      # nenhum preço do teste é conhecido
    for d in datas:
        janela = df.loc[d - pd.Timedelta(days=LOOKBACK):d - pd.Timedelta(days=1), feats]
        assert len(janela) == LOOKBACK and not janela.isna().any().any()
        x = p["escala_X"].transform(janela)[np.newaxis]
        delta_hat = float(p["escala_y"].inverse_transform(modelo.predict(x, verbose=0))[0, 0])
        df.at[d, ALVO] = df.at[d - pd.Timedelta(days=1), ALVO] + delta_hat
        atualizar_derivadas(df, d, feats)
    return df.loc[datas, ALVO].astype(float).values


def prever_direto(modelo, p):
    deltas = p["escala_y"].inverse_transform(modelo.predict(p["X_prev"], verbose=0).reshape(-1, 1)).ravel()
    return p["P_T"] + np.cumsum(deltas)


# --------------------------------------------------------------------------- #
# Métricas e gravação incremental
# --------------------------------------------------------------------------- #
def metricas(real, prev, P_T):
    erro = real - prev
    deltas_prev = np.diff(np.concatenate([[P_T], prev]))
    return {"RMSE": np.sqrt(np.mean(erro ** 2)), "MAE": np.mean(np.abs(erro)),
            "MAPE": np.mean(np.abs(erro / real)) * 100,
            "inclinacao_dia": (prev[-1] - P_T) / HORIZONTE, "desvio_delta_prev": deltas_prev.std(ddof=1)}


def arquivos(etapa, cultura):
    pasta = PASTA_EXP / f"etapa{etapa}"
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta / f"etapa{etapa}_parcial_{cultura}.csv", pasta / f"etapa{etapa}_trajetorias_parcial_{cultura}.csv"


def resultados(etapa, cultura):
    """Resultados já gravados: consolidado (etapa<N>_sementes.csv) + parciais, sem duplicatas."""
    partes = []
    consolidado = PASTA_EXP / f"etapa{etapa}" / f"etapa{etapa}_sementes.csv"
    if consolidado.exists():
        partes.append(pd.read_csv(consolidado).query("cultura == @cultura"))
    arq, _ = arquivos(etapa, cultura)
    if arq.exists():
        partes.append(pd.read_csv(arq))
    if not partes:
        return pd.DataFrame(columns=["config", "semente", "RMSE"])
    return pd.concat(partes, ignore_index=True).drop_duplicates(["config", "semente"])


def ja_feitos(etapa, cultura):
    m = resultados(etapa, cultura)
    return set(zip(m["config"], m["semente"]))


def gravar(etapa, cultura, config, semente, real, prev, info):
    arq, arq_traj = arquivos(etapa, cultura)
    pd.DataFrame([{"etapa": etapa, "cultura": cultura, "config": config, "semente": semente, **info}]) \
        .round(6).to_csv(arq, mode="a", header=not arq.exists(), index=False)
    datas = pd.date_range(FIM_TREINO + pd.Timedelta(days=1), periods=HORIZONTE, freq="D")
    pd.DataFrame({"cultura": cultura, "config": config, "semente": semente, "data": datas.strftime("%Y-%m-%d"),
                  "real": real, "previsto": prev}).round(4) \
        .to_csv(arq_traj, mode="a", header=not arq_traj.exists(), index=False)


def rodar(etapa, cultura, config, semente, direta=False, cache={}):
    cfg = dict(CONFIGS[config])
    chave = (cultura, config, direta)
    if chave not in cache:
        cache.clear()
        gc.collect()
        cache[chave] = preparar(cultura, cfg, direta=direta)
    p = cache[chave]
    t0 = time.time()
    modelo, epocas, melhor = treinar(p, cfg["arq"], semente, saidas=HORIZONTE if direta else 1)
    t_treino = time.time() - t0
    prev = prever_direto(modelo, p) if direta else prever_recursivo(modelo, p)
    t_total = time.time() - t0
    real = p["dados"].loc[p["datas"], ALVO].values.astype(float)
    m = metricas(real, prev, p["P_T"])
    info = {**m, "epocas": epocas, "melhor_epoca": melhor, "tempo_treino_s": round(t_treino, 1),
            "tempo_total_s": round(t_total, 1), "n_features": len(p["features"])}
    del modelo
    keras.backend.clear_session()
    gc.collect()
    return real, prev, info


def log(etapa, cultura, config, semente, info, i, n):
    print(f"[etapa {etapa} | {cultura} | {i}/{n}] config {config:<11} semente {semente:>2}: épocas {info['epocas']:>3} "
          f"(melhor {info['melhor_epoca']:>3}) | RMSE {info['RMSE']:9.4f} | inclinação {info['inclinacao_dia']:+.3f}/dia "
          f"| desvio ΔP {info['desvio_delta_prev']:.4f} | treino {info['tempo_treino_s']:5.0f}s", flush=True)


# --------------------------------------------------------------------------- #
# Etapa 3: escolha do melhor conjunto de variáveis da Etapa 2
# --------------------------------------------------------------------------- #
def melhor_config_etapa2(cultura):
    """Menor RMSE médio nas 5 sementes entre a configuração A (atual) e as configurações da Etapa 2."""
    cand = []
    base = pd.read_csv(SAIDA / "metricas_lstm_sementes.csv").query("cultura == @cultura and semente in @SEMENTES_5")
    cand.append(("A", base["RMSE"].mean()))
    e2 = resultados(2, cultura)
    for cfg, g in e2.groupby("config"):
        if len(g) == len(SEMENTES_5):
            cand.append((cfg, g["RMSE"].mean()))
    cand.sort(key=lambda x: x[1])
    print(f"Etapa 3 — {cultura}: RMSE médio (5 sementes) por configuração: "
          + ", ".join(f"{c} = {r:.4f}" for c, r in cand), flush=True)
    return cand[0][0]


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cultura", required=True, choices=["arroz", "trigo"])
    ap.add_argument("--etapa", type=int, choices=[1, 2, 3])
    ap.add_argument("--validar", action="store_true", help="treina A com a semente 42 e confere o RMSE oficial")
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--sementes", nargs="+", type=int)
    args = ap.parse_args()
    cultura = args.cultura

    if args.validar:
        real, prev, info = rodar(0, cultura, "A", 42)
        ok = abs(info["RMSE"] / RMSE_OFICIAL_42[cultura] - 1) <= 0.01
        print(f"VALIDAÇÃO {cultura}: RMSE = {info['RMSE']:.4f} | oficial = {RMSE_OFICIAL_42[cultura]} | "
              f"{'OK' if ok else 'DIFERENTE'} | épocas {info['epocas']} | treino {info['tempo_treino_s']:.0f}s "
              f"| treino + previsão {info['tempo_total_s']:.0f}s", flush=True)
        sys.exit(0 if ok else 1)

    if args.etapa == 1:
        configs, sementes, direta = args.configs or ["B", "C", "D"], args.sementes or SEMENTES_10, False
    elif args.etapa == 2:
        configs, sementes, direta = args.configs or ETAPA2_ORDEM[cultura], args.sementes or SEMENTES_5, False
    elif args.etapa == 3:
        melhor = (args.configs or [melhor_config_etapa2(cultura)])[0]
        configs, sementes, direta = [melhor], args.sementes or SEMENTES_10, True
    else:
        ap.error("informe --etapa ou --validar")

    feitos = ja_feitos(args.etapa, cultura)
    nome = (lambda c: f"direta_{c}") if direta else (lambda c: c)   # nome gravado no CSV
    tarefas = [(nome(c), s) for c in configs for s in sementes]
    n = len(tarefas)
    print(f"Etapa {args.etapa} | {cultura} | configs {configs} | {len(sementes)} sementes | "
          f"{len(feitos & set(tarefas))}/{n} já gravados", flush=True)
    inicio = time.time()
    for i, (rotulo, semente) in enumerate(tarefas, 1):
        if (rotulo, semente) in feitos:
            continue
        config = rotulo.removeprefix("direta_") if direta else rotulo
        real, prev, info = rodar(args.etapa, cultura, config, semente, direta=direta)
        gravar(args.etapa, cultura, rotulo, semente, real, prev, info)
        log(args.etapa, cultura, rotulo, semente, info, i, n)
    print(f"Etapa {args.etapa} | {cultura} concluída em {(time.time() - inicio) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
