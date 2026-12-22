"""Programa de la Proposición 1 (Clarabel) y máxima verosimilitud exacta."""
import cvxpy as cp
import numpy as np
from scipy.optimize import minimize

from modelo import log_verosimilitud


def resolver_proposicion1(diferencias, mascara=None):
    """Resuelve min Σ_t ‖máscara ∘ (ΔW Σ + Σ ΔW)‖²_F, con Σ ⪰ 0 y tr Σ = 1.

    Sin ``mascara`` se prohíbe solo la diagonal. Es la formulación de la
    sección 4 del cuaderno del 21-12-2026: matriz de la forma cuadrática en
    vec(Σ), raíz por valores propios y Clarabel. El óptimo está en el borde del
    cono, así que los valores propios casi nulos (y todo lo que dependa de
    ellos, como la verosimilitud) cambian con la formulación; ver
    ``sensibilidad.py``. Devuelve (Σ, estado del solver).
    """
    n = diferencias[0].shape[0]
    identidad = np.eye(n)
    if mascara is None:
        mascara = 1.0 - identidad
    activas = mascara.flatten(order="F") > 0
    H = np.zeros((n * n, n * n))
    for D in diferencias:
        # vec(SD + DS) = K vec(S), en orden de columnas y con D simétrica
        K = (np.kron(D, identidad) + np.kron(identidad, D))[activas]
        H += K.T @ K
    w, V = np.linalg.eigh((H + H.T) / 2)
    F = (V * np.sqrt(np.clip(w, 0, None))).T
    F /= np.sqrt(np.abs(F).max())

    S = cp.Variable((n, n), PSD=True)
    problema = cp.Problem(cp.Minimize(cp.sum_squares(F @ cp.vec(S, order="F"))),
                          [cp.trace(S) == 1])
    problema.solve(solver=cp.CLARABEL)
    return (S.value + S.value.T) / 2, problema.status


def maxima_verosimilitud(diferencias, inicial=None, max_iter=3000):
    """L-BFGS sobre el factor de Cholesky de Σ, normalizada a traza uno.

    El problema no es convexo: el resultado es un óptimo local. ``inicial`` (por
    defecto I/n) debe ser definida positiva. El objetivo omite las constantes,
    como en el cuaderno del 21-12-2026: L-BFGS-B se detiene por reducción
    relativa, así que sumarlas cambia dónde para. Devuelve (Σ, resultado de
    scipy).
    """
    n = diferencias[0].shape[0]
    tril = np.tril_indices(n)
    if inicial is None:
        inicial = np.eye(n) / n

    N = len(diferencias) * n * (n - 1) // 2

    def sigma_de(x):
        C = np.zeros((n, n))
        C[tril] = x
        return C, C @ C.T

    def objetivo(x):
        C, sigma = sigma_de(x)
        ll, G = log_verosimilitud(sigma, diferencias, con_gradiente=True)
        valor = -ll - 0.5 * N + 0.5 * N * np.log(N)
        return valor, -(2.0 * G @ C)[tril]

    x0 = np.linalg.cholesky(inicial)[tril]
    res = minimize(objetivo, x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter})
    sigma = sigma_de(res.x)[1]
    return sigma / np.trace(sigma), res
