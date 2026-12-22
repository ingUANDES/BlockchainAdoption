"""Proposición 1 y verosimilitud exacta con la diagonal prohibida.

Bajo el Supuesto 1, y con la diagonal prohibida, para cada par i<j

    y_ij(t) = [ΔW(t) Σ + Σ ΔW(t)]_ij

es N(0, σ²), independiente entre pares y en t. El operador lineal que lleva las
p = n(n−1)/2 entradas de ΔW(t) a y(t) depende de Σ, así que la densidad de ΔW
incluye |det L_Σ|, factor que la Proposición 1 no tiene.
"""
import numpy as np


def pares(n):
    """Índices (i, j) con i<j: las aristas permitidas."""
    return np.triu_indices(n, 1)


def operador(sigma):
    """Matriz p×p de L_Σ: X ↦ (XΣ + ΣX) fuera de la diagonal, X simétrica."""
    n = sigma.shape[0]
    i, j = pares(n)
    d = np.eye(n)
    # fila (i,j), columna (k,l), con X = E_kl + E_lk
    return (d[np.ix_(i, i)] * sigma[np.ix_(j, j)]
            + d[np.ix_(i, j)] * sigma[np.ix_(j, i)]
            + d[np.ix_(j, i)] * sigma[np.ix_(i, j)]
            + d[np.ix_(j, j)] * sigma[np.ix_(i, i)])


def residuos(sigma, diferencias):
    """ΔW Σ + Σ ΔW con la diagonal anulada, arreglo (T, n, n)."""
    r = diferencias @ sigma
    r = r + r.transpose(0, 2, 1)
    return r * (1.0 - np.eye(sigma.shape[0]))


def objetivo_proposicion1(sigma, diferencias):
    """Objetivo de la Proposición 1: Σ_t ‖máscara ∘ (ΔW Σ + Σ ΔW)‖²_F."""
    return float(np.sum(residuos(sigma, diferencias) ** 2))


def log_verosimilitud(sigma, diferencias, con_gradiente=False,
                      constante=False):
    """Log-verosimilitud exacta de las diferencias, con σ² concentrada.

    Es invariante a la escala de Σ. Con ``con_gradiente`` devuelve además el
    gradiente respecto de Σ (matriz simétrica). Por defecto omite el término
    constante −(N/2)·ln 2π, con N = T·p, igual que las cifras del 21-12-2026;
    las diferencias entre matrices Σ no cambian. Con ``constante=True`` lo
    incluye.
    """
    n = sigma.shape[0]
    if np.linalg.eigvalsh((sigma + sigma.T) / 2)[0] < -1e-8 * np.trace(sigma):
        raise ValueError("Σ no es semidefinida positiva")
    T = diferencias.shape[0]
    L = operador(sigma)
    N = T * L.shape[0]
    logdet = np.linalg.slogdet(L)[1]
    r = residuos(sigma, diferencias)
    rss = 0.5 * np.sum(r ** 2)
    ll = T * logdet - 0.5 * N * (np.log(rss / N) + 1.0)
    if constante:
        ll -= 0.5 * N * np.log(2 * np.pi)
    if not con_gradiente:
        return float(ll)

    inv = np.linalg.inv(L)
    i, j = pares(n)
    # K[a,b,c,d] = (E L⁻¹ B): filas (a,b) de X simétrica, columnas (c,d), c<d
    K = np.zeros((n, n, n, n))
    a, b, c, d = i[:, None], j[:, None], i[None, :], j[None, :]
    K[a, b, c, d] = inv
    K[b, a, c, d] = inv
    # d log|det L| = tr(E L⁻¹ B (dΣ⊗I + I⊗dΣ))
    g_det = np.einsum("abad->bd", K) + np.einsum("abcb->ca", K)
    g_det = 0.5 * (g_det + g_det.T)
    g_rss = np.sum(diferencias @ r + r @ diferencias, axis=0)
    g_rss = 0.5 * (g_rss + g_rss.T)
    return float(ll), T * g_det - 0.5 * N / rss * g_rss


def espectro(sigma):
    """Valores propios de mayor a menor."""
    return np.linalg.eigvalsh((sigma + sigma.T) / 2)[::-1]


def rango_efectivo(sigma):
    """(tr Σ)² / ‖Σ‖²_F."""
    e = espectro(sigma)
    return float(e.sum() ** 2 / np.sum(e ** 2))
