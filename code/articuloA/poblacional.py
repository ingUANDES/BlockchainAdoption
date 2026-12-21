"""Óptimo poblacional del objetivo de la Proposición 1 (sección 1, issue #12).

No usa el material de los autores.

    python poblacional.py
"""
import cvxpy as cp
import numpy as np


def optimo_poblacional(l0):
    """Programa cuadrático convexo en los valores propios de la estimación."""
    n = len(l0)
    l = cp.Variable(n, nonneg=True)
    i, j = np.triu_indices(n)
    objetivo = cp.sum(cp.multiply(1 / (l0[i] + l0[j]) ** 2,
                                  cp.square(l[i] + l[j])))
    cp.Problem(cp.Minimize(objetivo), [cp.sum(l) == 1]).solve(solver=cp.CLARABEL)
    return np.sort(l.value)[::-1]


if __name__ == "__main__":
    print("n = 46, todas las aristas permitidas")
    for c in (1, 3, 10, 100, 4228):
        l0 = np.geomspace(c, 1, 46)
        l0 /= l0.sum()
        l = optimo_poblacional(l0)
        print(f"razón verdadera {c}: razón estimada {l[0] / max(l[-1], 1e-16):.3g} | "
              f"mín {l[-1]:.2e} | #<1e-6 {int(np.sum(l < 1e-6))}")
