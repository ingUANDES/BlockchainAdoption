"""Cifras sobre los datos OCDE (secciones 3 y 4 del cuaderno del 21-12-2026).

    python reproducir.py <ruta>/code
"""
import argparse

import numpy as np

from estimadores import maxima_verosimilitud, resolver_proposicion1
from material import cargar_diferencias, cargar_sigmas
from modelo import (espectro, log_verosimilitud, objetivo_proposicion1,
                    rango_efectivo)


def resumen(nombre, sigma, diferencias):
    e = espectro(sigma)
    # El cuaderno suma cada par i<j una vez: la mitad del objetivo publicado.
    print(f"{nombre}: traza {np.trace(sigma):.4f} | máx {e[0]:.4f} | "
          f"mín {e[-1]:.3e} | #<1e-6 {int(np.sum(e < 1e-6))} | "
          f"rango efectivo {rango_efectivo(sigma):.2f} | "
          f"objetivo (i<j) {objetivo_proposicion1(sigma, diferencias) / 2:.4e} | "
          f"log-verosimilitud {log_verosimilitud(sigma, diferencias):.1f}")


def main(carpeta):
    D = cargar_diferencias(carpeta)
    S0 = cargar_sigmas(carpeta)[0]
    resumen("Σ publicada", S0, D)
    S_sdp, estado = resolver_proposicion1(D)
    print(f"Clarabel: {estado}")
    resumen("Proposición 1", S_sdp, D)
    S_mle, res = maxima_verosimilitud(D, inicial=(S0 + S0.T) / 2)
    print(f"L-BFGS-B: {res.message} ({res.nit} iteraciones)")
    resumen("Máxima verosimilitud", S_mle, D)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("carpeta", help="carpeta code del material de los autores")
    main(p.parse_args().carpeta)
