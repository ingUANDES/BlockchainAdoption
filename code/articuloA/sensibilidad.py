"""Cuánto cambian las cifras del óptimo de la Proposición 1 con la formulación.

    python sensibilidad.py <ruta>/code
"""
import argparse

import cvxpy as cp
import numpy as np

from estimadores import resolver_proposicion1
from material import cargar_diferencias
from modelo import (espectro, log_verosimilitud, objetivo_proposicion1,
                    rango_efectivo)


def resolver_por_normas(diferencias, escala):
    """El mismo programa escrito como suma de normas, con ΔW/escala."""
    n = diferencias.shape[1]
    mascara = 1.0 - np.eye(n)
    S = cp.Variable((n, n), PSD=True)
    terminos = [cp.sum_squares(cp.multiply(mascara, (D / escala) @ S
                                           + S @ (D / escala)))
                for D in diferencias]
    cp.Problem(cp.Minimize(sum(terminos)),
               [cp.trace(S) == 1]).solve(solver=cp.CLARABEL)
    return (S.value + S.value.T) / 2


def main(carpeta):
    D = cargar_diferencias(carpeta)
    variantes = {
        "forma cuadrática (cuaderno)": lambda: resolver_proposicion1(D)[0],
        "suma de normas, sin escalar": lambda: resolver_por_normas(D, 1.0),
        "suma de normas, escalada": lambda: resolver_por_normas(D, np.abs(D).max()),
    }
    for nombre, resolver in variantes.items():
        S = resolver()
        print(f"{nombre}: objetivo (i<j) {objetivo_proposicion1(S, D) / 2:.4e} | "
              f"#<1e-6 {int(np.sum(espectro(S) < 1e-6))} | "
              f"rango efectivo {rango_efectivo(S):.3f} | "
              f"log-verosimilitud {log_verosimilitud(S, D):.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("carpeta", help="carpeta code del material de los autores")
    main(p.parse_args().carpeta)
