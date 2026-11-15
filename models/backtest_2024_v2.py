"""Opcional (v2): repete o backtest com o modelo treinado até 31/01/2024 e origens semanais em 2024 (01/02/2024 a 01/01/2025),
para ver se o resultado de 2025 se mantém em outro ano.

- LSTM v2: executa cópias de lstm_<cultura>_v2.ipynb com FIM_TREINO_BT = 2024-01-31 e FIM_TREINO = 2025-01-31, só até a
  exportação do backtest (o modelo, os atributos e os hiperparâmetros não mudam). As cópias executadas ficam em
  models/outputs/v2/bt2024/ como registro.
- SARIMA/SARIMAX: backtest_estatisticos_v2.py --fim-treino-bt 2024-01-31 --sem-oficial.
- Comparação: as mesmas métricas, horizontes e teste de Diebold-Mariano de comparacao_v2.py.

Saídas (models/outputs/v2/bt2024/): backtest_<cultura>.csv, backtest_estatisticos_<cultura>.csv, metricas_backtest_2024.csv,
metricas_horizonte_2024.csv, diebold_mariano_2024.csv, bt2024_rmse_horizonte.png e os notebooks executados.

Uso (na pasta do TCC):  python models/backtest_2024_v2.py
"""
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
MODELS = BASE / "models"
PASTA = MODELS / "outputs" / "v2" / "bt2024"
sys.path.insert(0, str(MODELS))
import comparacao_v2 as C   # noqa: E402


def notebook_2024(cultura):
    nb = nbformat.read(MODELS / f"lstm_{cultura}_v2.ipynb", as_version=4)
    fim = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and f"backtest_{cultura}.csv" in c.source)
    nb.cells = nb.cells[:fim + 1]                      # só até a exportação do backtest
    cfg = nb.cells[1]
    trocas = [('FIM_TREINO    = "2026-01-31"', 'FIM_TREINO    = "2025-01-31"'),
              ('FIM_TREINO_BT = "2025-01-31"', 'FIM_TREINO_BT = "2024-01-31"'),
              ('PASTA_SAIDA   = "outputs/v2"', 'PASTA_SAIDA   = "outputs/v2/bt2024"')]
    for a, b in trocas:
        assert cfg.source.count(a) == 1, a
        cfg.source = cfg.source.replace(a, b)
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    return nb


def main():
    PASTA.mkdir(parents=True, exist_ok=True)
    tempos = {}
    for cultura in ["arroz", "trigo"]:
        if (PASTA / f"backtest_{cultura}.csv").exists():
            print(f"LSTM {cultura}: backtest de 2024 já existe, pulando")
            continue
        t0 = time.time()
        nb = notebook_2024(cultura)
        NotebookClient(nb, timeout=10800, kernel_name="python3", resources={"metadata": {"path": str(MODELS)}}).execute()
        nbformat.write(nb, PASTA / f"lstm_{cultura}_v2_bt2024.ipynb")
        tempos[f"LSTM {cultura}"] = time.time() - t0
        print(f"LSTM {cultura}: {tempos[f'LSTM {cultura}'] / 60:.1f} min", flush=True)

    t0 = time.time()
    subprocess.run([sys.executable, str(MODELS / "backtest_estatisticos_v2.py"), "--fim-treino-bt", "2024-01-31",
                    "--saida", "models/outputs/v2/bt2024", "--sem-oficial"], check=True, cwd=BASE)
    tempos["SARIMA/SARIMAX"] = time.time() - t0

    res = {"bt": [], "hz": [], "dm": []}
    curvas_todas = {}
    for cultura in C.CULTURAS:
        bt = pd.concat([pd.read_csv(PASTA / f"backtest_{cultura}.csv", parse_dates=["origem"]),
                        pd.read_csv(PASTA / f"backtest_estatisticos_{cultura}.csv", parse_dates=["origem"])], ignore_index=True)
        assert len({frozenset(g["origem"]) for _, g in bt.groupby("modelo")}) == 1, "origens diferentes entre modelos"
        resumo, _ = C.resumo_backtest(bt, cultura)
        hz, curvas = C.por_horizonte(bt, cultura)
        res["bt"].append(resumo); res["hz"].append(hz); res["dm"].append(C.testes_dm(bt, cultura))
        curvas_todas[cultura] = (curvas, int(resumo["n_origens"].iloc[0]), bt["origem"].min(), bt["origem"].max())
    for k, arq in [("bt", "metricas_backtest_2024.csv"), ("hz", "metricas_horizonte_2024.csv"), ("dm", "diebold_mariano_2024.csv")]:
        pd.concat(res[k], ignore_index=True).round(4).to_csv(PASTA / arq, index=False)

    fig, eixos = plt.subplots(1, 2, figsize=(14, 5.2))
    h = np.arange(1, C.HORIZONTE + 1)
    for ax, (cultura, unidade) in zip(eixos, C.CULTURAS.items()):
        curvas, n, o1, o2 = curvas_todas[cultura]
        for m in C.MODELOS:
            ax.plot(h, curvas[m], color=C.CORES[m], ls=C.ESTILO.get(m, "-"), lw=2.4 if m == "LSTM ensemble" else 1.6, label=C.rotulo(m))
        for marca in (7, 15, 30):
            ax.axvline(marca, color="gray", ls=":", lw=0.9)
        ax.set_title(f"{cultura.capitalize()} — backtest 2024 ({n} origens, {o1:%d/%m/%Y} a {o2:%d/%m/%Y})")
        ax.set_xlabel("Horizonte h (dias após a origem)"); ax.set_ylabel(f"RMSE dos dias 1 a h ({unidade})")
        ax.set_xlim(0.5, C.HORIZONTE + 0.5); ax.set_ylim(0, None)
        ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(PASTA / "bt2024_rmse_horizonte.png", dpi=200)
    plt.close(fig)

    print("\nTempos:", {k: f"{v / 60:.1f} min" for k, v in tempos.items()})
    for k in ("bt", "hz", "dm"):
        print("\n" + pd.concat(res[k], ignore_index=True).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
