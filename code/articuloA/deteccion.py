"""Detección de fuente: operador de los autores y operador con diagonal prohibida.

    python deteccion.py <ruta>/code [--salida resultados]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from material import cargar_sigmas
from modelo import operador


def _aciertos(respuesta, k):
    """Por fuente: ¿está la propia entrada entre las k de mayor cambio?"""
    top = np.argsort(np.abs(respuesta), axis=0)[-k:]
    return np.any(top == np.arange(respuesta.shape[1]), axis=0)


def tasas_autores(sigma, k=1):
    """Operador n²×n² de or-figures.ipynb, sobre las n² fuentes.

    Devuelve (todas, fuera de la diagonal, diagonales).
    """
    n = sigma.shape[0]
    identidad = np.eye(n)
    acierto = _aciertos(np.linalg.inv(np.kron(sigma, identidad)
                                      + np.kron(identidad, sigma)), k)
    diagonal = np.arange(n * n) % (n + 1) == 0
    return acierto.mean(), acierto[~diagonal].mean(), acierto[diagonal].mean()


def tasa_diagonal_prohibida(sigma, k=1):
    """Operador sobre los pares i<j, sobre todas las fuentes permitidas."""
    return _aciertos(np.linalg.inv(operador(sigma)), k).mean()


def tabla(carpeta, muestras=(0, 46, 71, 96)):
    """La tabla del issue de detección. m = 0 es la Σ publicada."""
    sigmas = cargar_sigmas(carpeta)
    filas = []
    for m in muestras:
        S = sigmas[m] * (m / (m - 1) if m > 0 else 1)
        todas, fuera, diagonales = tasas_autores(S, 1)
        filas.append({"m": m, "authors_top1_all": todas,
                      "authors_top1_offdiag": fuera,
                      "authors_top1_diagsources": diagonales,
                      "consistent_top1": tasa_diagonal_prohibida(S, 1),
                      "authors_top10": tasas_autores(S, 10)[0],
                      "consistent_top10": tasa_diagonal_prohibida(S, 10)})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("carpeta", help="carpeta code del material de los autores")
    p.add_argument("--salida", default=Path(__file__).parent / "resultados")
    a = p.parse_args()
    t = tabla(a.carpeta)
    print(t.round(3).to_string(index=False))
    Path(a.salida).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(a.salida) / "source_detection_oecd_recheck.csv", index=False)
