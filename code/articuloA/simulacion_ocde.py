"""Diseño OCDE: Proposición 1 frente a máxima verosimilitud (sección 5, issue #13).

Dos réplicas por escenario.

    python simulacion_ocde.py <ruta>/code [--salida resultados]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from estimadores import maxima_verosimilitud, resolver_proposicion1
from material import cargar_diferencias, cargar_sigmas
from modelo import espectro, operador, pares

SEMILLA = 2026


def medidas(sigma):
    e = espectro(sigma)
    e = e / e.sum()
    return {"max": e[0], "min": e[-1], "second_min": e[-2],
            "n_below_1e4": int(np.sum(e < 1e-4)), "top5": e[:5].sum(),
            "eff_rank": 1 / np.sum(e ** 2)}


def main(carpeta, salida):
    D = cargar_diferencias(carpeta)
    S0 = cargar_sigmas(carpeta)[0]
    T, n = D.shape[0], D.shape[1]
    i, j = pares(n)
    S_mle, _ = maxima_verosimilitud(D, inicial=(S0 + S0.T) / 2)
    ev, U = np.linalg.eigh(S_mle)
    verdades = {"flat I/46": np.eye(n) / n,
                "MLE floored at 1e-3": U @ np.diag(np.maximum(ev, 1e-3)) @ U.T}
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for nombre, verdad in verdades.items():
        verdad = verdad / np.trace(verdad)
        inversa = np.linalg.inv(operador(verdad))
        for r in range(2):
            Y = rng.normal(size=(T, len(i))) @ inversa.T
            sim = np.zeros((T, n, n))
            sim[:, i, j] = Y
            sim += sim.transpose(0, 2, 1)
            S_sdp, _ = resolver_proposicion1(sim)
            S_hat, _ = maxima_verosimilitud(sim, inicial=S_sdp + 0.05 * np.eye(n) / n
                                            + 1e-10 * np.eye(n),
                                            max_iter=1500)
            for estimador, S in [("truth", verdad), ("SDP (Prop.1)", S_sdp),
                                 ("exact MLE", S_hat)]:
                filas.append({"truth": nombre, "rep": r, "estimator": estimador,
                              **medidas(S)})
    df = pd.DataFrame(filas)
    print(df.groupby(["truth", "estimator"])[["eff_rank", "top5", "n_below_1e4",
                                              "min"]].mean().round(4).to_string())
    Path(salida).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(salida) / "bootstrap_oecd_design_sdp_vs_mle.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("carpeta", help="carpeta code del material de los autores")
    p.add_argument("--salida", default=Path(__file__).parent / "resultados")
    a = p.parse_args()
    main(a.carpeta, a.salida)
