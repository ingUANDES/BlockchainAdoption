"""Lectura del material suplementario de Jalan, Chakrabarti y Sarkar (2024).

El material (``opre.2022.0678.sm2.zip``, https://doi.org/10.1287/opre.2022.0678)
es de los autores y no se versiona. Todas las funciones reciben la ruta a su
carpeta ``code``, la que contiene ``data/oecd/``.
"""
from pathlib import Path

import numpy as np

ARCHIVO_SIGMA = "all_sigma_subsamples_dict_oecd_float64.npz"
ARCHIVO_DIFERENCIAS = "oecd_diffs_scaled_1eminus5.npz"


def cargar_sigmas(carpeta):
    """Diccionario {m: Σ}. La clave 0 es la Σ publicada; el resto, muestrales."""
    with np.load(Path(carpeta) / "data" / "oecd" / ARCHIVO_SIGMA,
                 allow_pickle=False) as z:
        return {int(k): z["args"][i] for i, k in enumerate(z["kwds"])}


def cargar_diferencias(carpeta):
    """Las diferencias W(t+1) − W(t), arreglo (T, n, n), con diagonal nula."""
    with np.load(Path(carpeta) / "data" / "oecd" / ARCHIVO_DIFERENCIAS,
                 allow_pickle=False) as z:
        d = np.stack([z[f"array_{t}"] for t in range(len(z.files))])
    # Celda 28 de or-figures.ipynb (get_s_mat): se anula la diagonal prohibida.
    return d * (1.0 - np.eye(d.shape[1]))
