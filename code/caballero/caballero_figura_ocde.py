"""Genera la figura de los resultados del caso OCDE (Figura 4.2 de la memoria).

Reproduce los dos resultados empíricos de Jalan, Chakrabarti y Sarkar (2024) a
partir de su material suplementario, que no se versiona aquí porque es de los
autores. El material está en https://doi.org/10.1287/opre.2022.0678 y trae una
carpeta ``code`` con los datos en ``code/data``.

El panel izquierdo muestra el espectro de la matriz que el programa semidefinido
infiere con las 49 diferencias trimestrales, y el de las estimaciones construidas
con m = 46, 71 y 96 muestras, con la corrección de Bessel k/(k-1). El panel
derecho muestra la tasa de acierto en la detección de la fuente sobre 500
réplicas, exacta y entre los diez contratos más movidos.

El código es el de la celda que produjo la figura el 8 de octubre de 2026, con el
estilo de matplotlib escrito aquí en lugar de la función de estilo del entorno
de entonces.

    python caballero_figura_ocde.py <ruta>/code fig_jalan_ocde_resultados.png
"""
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

AZUL = "#1f3b73"
TONOS = {46: "#d1b4a0", 71: "#c07a4a", 96: "#8c3b10"}


def espectro(M):
    """Valores propios en valor absoluto, de mayor a menor."""
    return np.sort(np.abs(np.linalg.eigvals(M)))[::-1]


def main(carpeta, salida):
    datos = Path(carpeta) / "data"
    z = np.load(datos / "oecd" / "all_sigma_subsamples_dict_oecd_float64.npz",
                allow_pickle=False)
    claves, matrices = list(z["kwds"]), z["args"]
    sigma = {int(k): matrices[claves.index(k)] for k in claves}

    det = datos / "source-detection"
    rec1 = pd.read_csv(det / "recovery_dict_500_runs_oecd.csv").iloc[0, 1:]
    rec10 = pd.read_csv(det / "recovery_dict_500_runs_oecd_top_10.csv").iloc[0, 1:]
    ms = np.array([int(c) for c in rec1.index])
    y1, y10 = rec1.values.astype(float), rec10.values.astype(float)

    n = sigma[0].shape[0]
    ev = espectro(sigma[0])
    print(f"n = {n}, valor propio mayor = {ev[0]:.4f}, menor = {ev[-1]:.2e}, "
          f"órdenes de magnitud = {np.log10(ev[0] / ev[-1]):.2f}")
    print(f"acierto exacto con m = {ms[-1]}: {y1[-1]:.3f}, "
          f"entre los diez: {y10[-1]:.3f}")

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ax = axes[0]
    ax.plot(np.arange(n), ev, marker="o", ms=3.2, lw=0, color=AZUL,
            label=r"$\hat\Sigma$ del SDP (49 trimestres)")
    for k in (46, 71, 96):
        ax.plot(np.arange(n), espectro(k / (k - 1.0) * sigma[k]), marker=".",
                ms=3.0, lw=0, color=TONOS[k], label=f"remuestreo, m={k}")
    ax.set_yscale("log")
    ax.set_xlabel("Índice del valor propio, ordenado")
    ax.set_ylabel("Valor propio")
    ax.set_title("El espectro inferido está muy sesgado", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=6)
    ax.margins(0.04)

    ax = axes[1]
    ax.plot(ms, y10, marker="o", ms=4, color=AZUL,
            label="entre los 10 contratos más movidos")
    ax.plot(ms, y1, marker="s", ms=4, color=TONOS[71], label="contrato exacto")
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel(r"Muestras $m$ usadas para estimar $\hat\Sigma$")
    ax.set_ylabel("Tasa de acierto (500 réplicas)")
    ax.set_title("Localizar el shock exige muchas muestras", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6)
    ax.annotate(f"{y1[-1]:.2f}", xy=(ms[-1], y1[-1]), xytext=(-2, -11),
                textcoords="offset points", fontsize=6, ha="right",
                color=TONOS[71])
    ax.margins(0.04)

    fig.tight_layout()
    fig.savefig(salida, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
