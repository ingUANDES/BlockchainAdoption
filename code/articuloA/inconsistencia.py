"""Verificación numérica de paper/articuloA/secciones/inconsistencia.tex.

Límite Σ* del programa de la Proposición 1 y su diferencia con la máxima
verosimilitud. Todo es sintético y σ₀ = 1; no usa el material de los autores.

    python inconsistencia.py > resultados/inconsistencia.txt

Cada función imprime lo observado, incluidas las violaciones, con la tolerancia
usada. Las semillas son fijas.
"""
import platform
import time
import warnings
from fractions import Fraction

import cvxpy as cp
import mpmath as mp
import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import least_squares, minimize

from modelo import operador, pares, rango_efectivo
from poblacional import optimo_poblacional

RAIZ2 = np.sqrt(2.0)
TOL_SDP = dict(tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12,
               tol_ktratio=1e-10, max_iter=500)


# ---------------------------------------------------------------- KKT exacto

def matriz_kkt(l0, lazos=True):
    """A_λ (con lazos) o A° (sin lazos) para el espectro o las varianzas l0."""
    l0 = np.asarray(l0, float)
    A = 1.0 / (l0[:, None] + l0[None, :]) ** 2
    fuera = A - np.diag(np.diag(A))
    propia = 1.0 / l0 ** 2 if lazos else 0.0
    return fuera + np.diag(fuera.sum(1) + propia)


def _resolver_unos(A):
    """z = A⁻¹1 con escalado diagonal."""
    d = 1.0 / np.sqrt(np.diag(A))
    return d * np.linalg.solve(A * np.outer(d, d), d)


def _bien_condicionada(A):
    d = 1.0 / np.sqrt(np.diag(A))
    return np.linalg.cond(A * np.outer(d, d)) < 1e8


def _matriz_mp(l0, lazos):
    """A_λ o A° en la precisión activa de mpmath, armada desde l0."""
    n = len(l0)
    l = [mp.mpf(float(v)) for v in l0]
    A = mp.matrix(n, n)
    for k in range(n):
        for j in range(n):
            if j != k:
                A[k, j] = 1 / (l[k] + l[j]) ** 2
        A[k, k] = mp.fsum(A[k, j] for j in range(n) if j != k)
        if lazos:
            A[k, k] += 1 / l[k] ** 2
    return A


def _soporte_mp(A, S):
    """(x en el soporte S, f, h − f fuera de S) con la matriz mpmath A."""
    z = mp.lu_solve(mp.matrix([[A[i, j] for j in S] for i in S]),
                    mp.matrix([1] * len(S)))
    total = mp.fsum(z)
    x = [v / total for v in z]
    f = 1 / total
    fuera = [mp.fsum(A[j, i] * x[a] for a, i in enumerate(S)) - f
             for j in range(A.rows) if j not in S]
    return x, f, fuera


def optimo_kkt(l0, lazos=True):
    """Minimizador de xᵀAx en el símplex por conjunto activo.

    Devuelve (x, tamaño del soporte, f, holgura): holgura es min(h_j − f) fuera
    del soporte (inf si el soporte es completo). x queda en el orden de l0. Si A
    está mal condicionada (espectros muy dispersos) se resuelve a 50 dígitos.
    """
    l0 = np.asarray(l0, float)
    orden = np.argsort(-l0, kind="stable")
    A = matriz_kkt(l0[orden], lazos)
    n = len(l0)
    if not _bien_condicionada(A):
        with mp.workdps(50):
            Am = _matriz_mp(l0[orden], lazos)
            for k in range(n, 0, -1):
                xs, f, fuera = _soporte_mp(Am, range(k))
                if min(xs) > 0 and (not fuera or min(fuera) >= 0):
                    salida = np.zeros(n)
                    salida[orden[:k]] = [float(v) for v in xs]
                    return (salida, k, float(f),
                            float(min(fuera)) if fuera else np.inf)
    else:
        for k in range(n, 0, -1):
            z = _resolver_unos(A[:k, :k])
            if np.all(z > 0):
                x = np.r_[z / z.sum(), np.zeros(n - k)]
                h = A @ x
                f = float(x @ h)
                if k == n or h[k:].min() - f >= -1e-12 * f:
                    salida = np.empty(n)
                    salida[orden] = x
                    holgura = float(h[k:].min() - f) if k < n else np.inf
                    return salida, k, f, holgura
    print("AVISO: ningún prefijo cumple KKT; se usa SLSQP para l0 =", l0)
    d = 1.0 / np.sqrt(np.diag(A))
    r = minimize(lambda v: (v * d) @ A @ (v * d), 1 / (n * d),
                 jac=lambda v: 2 * d * (A @ (v * d)), method="SLSQP",
                 bounds=[(0, None)] * n, options={"ftol": 1e-16},
                 constraints={"type": "eq", "fun": lambda v: (v * d).sum() - 1})
    x = np.where(r.x * d > 1e-12, r.x * d, 0.0)
    x /= x.sum()
    h = A @ x
    f = float(x @ h)
    salida = np.empty(n)
    salida[orden] = x
    holgura = float(np.min(h[x == 0] - f)) if np.any(x == 0) else np.inf
    return salida, int(np.sum(x > 0)), f, holgura


def certificar_kkt(l0, lazos=True, digitos=50):
    """Repite la comprobación KKT con mpmath sobre el soporte de optimo_kkt.

    Devuelve (mínimo de z normalizado en el soporte, holgura mínima fuera).
    """
    x = optimo_kkt(l0, lazos)[0]
    with mp.workdps(digitos):
        xs, _, fuera = _soporte_mp(_matriz_mp(l0, lazos),
                                   [k for k in range(len(l0)) if x[k] > 0])
        return float(min(xs)), float(min(fuera)) if fuera else np.inf


def _certificado_ok(cert):
    return "sí" if cert[0] > 0 and cert[1] > 0 else "NO"


def tabla_poblacional(n=46, razones=(1, 3, 10, 100, 4228)):
    """Tabla del límite poblacional con espectro geométrico de razón c."""
    filas = []
    for c in razones:
        l0 = np.geomspace(c, 1, n)
        l0 /= l0.sum()
        for lazos in (True, False):
            x, k, _, holgura = optimo_kkt(l0, lazos)
            cert = certificar_kkt(l0, lazos)
            positivos = x[x > 0]
            fila = dict(c=c, lazos=lazos, k=k, nulos=int(np.sum(x == 0)),
                        maximo=x.max(), minimo=positivos.min(),
                        razon=x.max() / positivos.min(),
                        ref0=rango_efectivo(np.diag(l0)),
                        ref=rango_efectivo(np.diag(x)),
                        holgura=holgura, cert=cert)
            filas.append(fila)
            red = "todos los pares" if lazos else "sin lazos, Σ0 diag"
            h = "—" if np.isinf(holgura) else f"{holgura:.3e}"
            hm = "—" if np.isinf(cert[1]) else f"{cert[1]:.3e}"
            print(f"n={n} c={c} | {red} | soporte {k} | nulos {fila['nulos']} | "
                  f"máx {fila['maximo']:.4e} | mín>0 {fila['minimo']:.4e} | "
                  f"razón {fila['razon']:.4g} | r_ef(Σ0) {fila['ref0']:.3f} | "
                  f"r_ef(Σ*) {fila['ref']:.3f} | holgura {h} | mpmath "
                  f"{_certificado_ok(cert)} (mín z {cert[0]:.3e}, holgura {hm})")
            if lazos:
                l = optimo_poblacional(l0)
                print(f"    poblacional.py (solver): razón "
                      f"{l[0] / max(l[-1], 1e-16):.3g} | mín {l[-1]:.2e} | "
                      f"#<1e-6 {int(np.sum(l < 1e-6))} || exacto: razón max/min>0 "
                      f"{fila['razon']:.3g}, ceros exactos {fila['nulos']}, "
                      f"#<1e-6 {int(np.sum(x < 1e-6))} | máx|x_solver−x_exacto| "
                      f"{np.abs(l - np.sort(x)[::-1]).max():.2e}")
    return filas


# ------------------------------------------------------------ redes generales

def completa_lazos(n):
    return [(i, j) for i in range(n) for j in range(i, n)]


def completa_sin_lazos(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


TRIANGULO_LAZO = [(0, 1), (0, 2), (1, 2), (0, 0)]


def estrella(q):
    return [(0, 0)] + [(0, i) for i in range(1, q + 1)]


def redes_prueba():
    """(nombre, n, aristas) de las redes de prueba."""
    redes = []
    for n in (3, 4, 5):
        redes.append((f"completa con lazos n={n}", n, completa_lazos(n)))
        redes.append((f"completa sin lazos n={n}", n, completa_sin_lazos(n)))
    redes.append(("triángulo con lazo en 1", 3, TRIANGULO_LAZO))
    for q in (1, 2, 4):
        redes.append((f"estrella con lazo q={q}", q + 1, estrella(q)))
    return redes


def base_red(n, aristas):
    """Base ortonormal (d_E, n, n) de las simétricas con soporte en E."""
    B = np.zeros((len(aristas), n, n))
    for e, (i, j) in enumerate(aristas):
        if i == j:
            B[e, i, i] = 1.0
        else:
            B[e, i, j] = B[e, j, i] = 1.0 / RAIZ2
    return B


_TENSORES = {}


def tensor_red(n, aristas):
    """T[g,e,a] = <B_g, S_a B_e + B_e S_a>, con (S_a) base de Sym_n."""
    clave = (n, tuple(aristas))
    if clave not in _TENSORES:
        B = base_red(n, aristas)
        S = base_red(n, completa_lazos(n))
        SB = np.einsum("aij,ejk->aeik", S, B)
        _TENSORES[clave] = np.einsum("gik,aeik->gea", B,
                                     SB + SB.transpose(0, 1, 3, 2))
    return _TENSORES[clave]


def coordenadas(S):
    """Coordenadas de S en la base ortonormal de Sym_n."""
    n = S.shape[0]
    return np.einsum("aij,ij->a", base_red(n, completa_lazos(n)), S)


def matriz(s, n):
    return np.einsum("a,aij->ij", s, base_red(n, completa_lazos(n)))


def operador_red(S, n, aristas):
    """Matriz d_E × d_E de L_S en la base de Sym_E."""
    return tensor_red(n, aristas) @ coordenadas(S)


def logdet_red(Sigma, n, aristas, umbral=1e-9):
    """log det L_Σ; −inf si el menor valor propio de L_Σ no supera el umbral."""
    w = np.linalg.eigvalsh(operador_red(Sigma, n, aristas))
    return float(np.sum(np.log(w))) if w[0] > umbral else -np.inf


def gradiente_jacobiano(Sigma, n, aristas):
    """∇φ_E(Σ) = 2 Σ_a η_a⁻¹ B_a², con los pares propios de L_Σ."""
    w, V = np.linalg.eigh(operador_red(Sigma, n, aristas))
    Ba = np.einsum("ea,eij->aij", V, base_red(n, aristas))
    return 2 * np.einsum("a,aij,ajk->ik", 1 / w, Ba, Ba)


def segundo_momento(Sigma0, n, aristas):
    """C_0 = L_{Σ0}⁻²."""
    inv = np.linalg.inv(operador_red(Sigma0, n, aristas))
    return inv @ inv


def forma_desde_momento(C, n, aristas):
    """Q[a,b] = Σ T[g,e,a] C[e,f] T[g,f,b]."""
    T = tensor_red(n, aristas)
    TC = np.einsum("gea,ef->gfa", T, C, optimize=True)
    Q = np.einsum("gfa,gfb->ab", TC, T, optimize=True)
    return (Q + Q.T) / 2


def forma_limite(Sigma0, n, aristas):
    """Q_0: matriz de q_0 en las coordenadas de Sym_n."""
    return forma_desde_momento(segundo_momento(Sigma0, n, aristas), n, aristas)


# Peor residuo KKT relativo entre todas las soluciones numéricas
RESIDUOS_KKT = []


def residuo_kkt(Q, Sigma):
    """max(−λmin Ψ, ‖ΨΣ‖)/‖Q‖, con Ψ = QΣ − q(Σ) I (0 en el óptimo)."""
    n = Sigma.shape[0]
    s = coordenadas(Sigma)
    Psi = matriz(Q @ s, n) - (s @ Q @ s) * np.eye(n)
    return max(-np.linalg.eigvalsh(Psi)[0],
               np.linalg.norm(Psi @ Sigma), 0.0) / np.linalg.norm(Q, 2)


def _pulir(Q, Sigma):
    """Refina una solución con rango fijo, Σ = YYᵀ, sobre las ecuaciones KKT."""
    n = Sigma.shape[0]
    w, V = np.linalg.eigh(Sigma)
    escala = np.linalg.norm(Q, 2)
    mejor, res_mejor = Sigma, residuo_kkt(Q, Sigma)
    rangos = {int(np.sum(w > t * w[-1])) for t in (1e-3, 1e-5, 1e-7)}
    for r in rangos:
        Y0 = V[:, -r:] * np.sqrt(np.clip(w[-r:], 0, None))
        s = coordenadas(Sigma)

        def f(v):
            Y = v[:-1].reshape(n, r)
            M = Y @ Y.T
            QM = matriz(Q @ coordenadas(M), n)
            return np.r_[((QM - v[-1] * np.eye(n)) @ Y / escala).ravel(),
                         np.trace(M) - 1]

        sol = least_squares(f, np.r_[Y0.ravel(), s @ Q @ s], method="lm",
                            xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200)
        Y = sol.x[:-1].reshape(n, r)
        M = Y @ Y.T
        M /= np.trace(M)
        res = residuo_kkt(Q, M)
        if res < res_mejor:
            mejor, res_mejor = M, res
    return mejor


def sdp_en_theta(Q, n):
    """min <Σ,QΣ> con Σ ⪰ 0 y tr Σ = 1 (Clarabel), seguido del refinamiento."""
    w, V = np.linalg.eigh(Q)
    F = (V * np.sqrt(np.clip(w, 0, None) / w[-1])).T
    P = base_red(n, completa_lazos(n)).reshape(len(Q), -1)
    S = cp.Variable((n, n), PSD=True)
    problema = cp.Problem(
        cp.Minimize(cp.sum_squares(F @ (P @ cp.vec(S, order="C")))),
        [cp.trace(S) == 1])
    with warnings.catch_warnings():  # la precisión se mide con residuo_kkt
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        problema.solve(solver=cp.CLARABEL, **TOL_SDP)
    v, U = np.linalg.eigh((S.value + S.value.T) / 2)
    M = (U * np.clip(v, 0, None)) @ U.T
    return _pulir(Q, M / np.trace(M))


def minimo_en_theta(Q, n, forzar_sdp=False):
    """Minimizador en Θ̄: forma cerrada si Σ♯ ⪰ 0; si no, programa."""
    if not forzar_sdp:
        w = np.linalg.eigvalsh(Q)
        if w[0] > 1e-12 * w[-1]:
            s = np.linalg.solve(Q, coordenadas(np.eye(n)))
            S = matriz(s, n)
            S /= np.trace(S)
            if np.linalg.eigvalsh(S)[0] >= 0:
                return S
    S = sdp_en_theta(Q, n)
    RESIDUOS_KKT.append(residuo_kkt(Q, S))
    return S


# Casos con cond(Q_0) > 1e10: (cond, resuelto a 50 dígitos)
MAL_CONDICIONADAS = []


def _forma_cerrada_mp(Sigma0, n, aristas, digitos=50):
    """Σ♯ = Q_0⁻¹I/tr armado y resuelto en mpmath; None si no es PSD."""
    with mp.workdps(digitos):
        def base(pares):
            salida = []
            for i, j in pares:
                B = mp.matrix(n, n)
                B[i, j] = B[j, i] = 1 if i == j else 1 / mp.sqrt(2)
                salida.append(B)
            return salida

        def interno(A, B):
            return mp.fsum(A[i, j] * B[i, j]
                           for i in range(n) for j in range(n))

        BE, BS = base(aristas), base(completa_lazos(n))

        def operador_mp(S):
            imagenes = [S * B + B * S for B in BE]
            return mp.matrix([[interno(G, X) for X in imagenes] for G in BE])

        inv = operador_mp(mp.matrix(Sigma0.tolist())) ** -1
        C = inv * inv
        L = [operador_mp(S) for S in BS]
        LC = [M * C for M in L]
        d = len(BE)
        Q = mp.matrix([[mp.fsum(X[g, e] * M[e, g] for g in range(d)
                                for e in range(d)) for M in L] for X in LC])
        identidad = mp.eye(n)
        s = mp.lu_solve(Q, mp.matrix([interno(identidad, S) for S in BS]))
        Sigma = mp.matrix(n, n)
        for a, S in enumerate(BS):
            Sigma += s[a] * S
        Sigma /= mp.fsum(Sigma[i, i] for i in range(n))
        if min(mp.eigsy(Sigma, eigvals_only=True)) < 0:
            return None
        return np.array([[float(Sigma[i, j]) for j in range(n)]
                         for i in range(n)])


def limite_programa(Sigma0, n, aristas, forzar_sdp=False):
    """Σ*: minimizador de q_0 en Θ̄.

    Si cond(Q_0) > 1e10 la doble precisión no basta y la forma cerrada se
    recalcula a 50 dígitos.
    """
    Q = forma_limite(Sigma0, n, aristas)
    if not forzar_sdp:
        cond = np.linalg.cond(Q)
        if cond > 1e10:
            S = _forma_cerrada_mp(Sigma0, n, aristas)
            MAL_CONDICIONADAS.append((cond, S is not None))
            if S is not None:
                return S
    return minimo_en_theta(Q, n, forzar_sdp)


def punto_consistencia(n, aristas, iteraciones=200000):
    """s°: argmax en el símplex de Σ_E log(s_i+s_j), por el algoritmo EM."""
    i, j = np.array(aristas).T
    s = np.full(n, 1 / n)
    for _ in range(iteraciones):
        t = 1 / (s[i] + s[j])
        g = np.bincount(i, t, n) + np.bincount(j, t, n)
        nuevo = s * g / len(aristas)
        nuevo /= nuevo.sum()
        cambio = np.abs(nuevo - s).max()
        s = nuevo
        if cambio < 1e-16:
            break
    return s


def covarianza_aleatoria(n, rng, gl=None):
    """Wishart normalizada a traza uno."""
    X = rng.standard_normal((n, gl or n + 2))
    S = X @ X.T
    return S / np.trace(S)


def simetrica(n, rng):
    X = rng.standard_normal((n, n))
    return (X + X.T) / 2


def con_espectro(l, rng):
    """Matriz con valores propios l y vectores propios aleatorios."""
    V = np.linalg.qr(rng.standard_normal((len(l), len(l))))[0]
    return (V * l) @ V.T


def muestra_momento(Sigma0, n, aristas, m, rng):
    """Ĉ = (1/m) Σ d_t d_tᵀ con d_t = L_{Σ0}⁻¹ z_t."""
    inv = np.linalg.inv(operador_red(Sigma0, n, aristas))
    d = rng.standard_normal((m, len(aristas))) @ inv
    return d.T @ d / m


# ------------------------------------------------------- teorema del óptimo

def comprobar_formula_q0(semilla=1):
    """Fórmula de q_0 en la base propia y óptimo KKT contra el programa."""
    rng = np.random.default_rng(semilla)
    for n in (3, 4, 5):
        aristas = completa_lazos(n)
        error_q, error_s, error_v, conm = 0.0, 0.0, 0.0, 0.0
        for _ in range(10):
            S0 = covarianza_aleatoria(n, rng)
            l, V = np.linalg.eigh(S0)
            Q = forma_limite(S0, n, aristas)
            c = 1 / (l[:, None] + l[None, :]) ** 2
            for _ in range(20):
                S = simetrica(n, rng)
                X = V.T @ S @ V
                f = sum((X[i, i] + X[j, j]) ** 2 * c[i, j] for i, j in aristas)
                for a, b in completa_sin_lazos(n):
                    otros = [k for k in range(n) if k not in (a, b)]
                    w = (0.5 / l[a] ** 2 + 0.5 / l[b] ** 2 + 4 * c[a, b]
                         + sum(c[a, k] + c[b, k] for k in otros))
                    f += w * X[a, b] ** 2
                q = coordenadas(S) @ Q @ coordenadas(S)
                error_q = max(error_q, abs(q - f) / q)
            x = optimo_kkt(l)[0]
            S_kkt = (V * x) @ V.T
            S_sdp = minimo_en_theta(Q, n, forzar_sdp=True)
            error_s = max(error_s, np.linalg.norm(S_sdp - S_kkt))
            error_v = max(error_v, np.abs(np.linalg.eigvalsh(S_sdp)
                                          - np.sort(x)).max())
            conm = max(conm, np.linalg.norm(S_sdp @ S0 - S0 @ S_sdp))
        print(f"n={n}: 10 Σ0, 200 Σ | error relativo máx. de q0 vs fórmula "
              f"{error_q:.1e} | programa vs KKT: máx‖ΔΣ*‖_F {error_s:.1e}, "
              f"máx|Δ valor propio| {error_v:.1e}, máx‖[Σ*,Σ0]‖ {conm:.1e}")


def espectro_aleatorio(n, rng, tipo):
    """Seis familias de espectros, con mínimo relativo recortado en 1e-12."""
    if tipo < 3:
        l = rng.dirichlet(np.full(n, (1.0, 0.3, 0.1)[tipo]))
    elif tipo < 5:
        l = np.exp((1.5, 5.0)[tipo - 3] * rng.standard_normal(n))
    else:  # dos grupos: k grandes y n−k pequeños
        k = rng.integers(1, n)
        u = 10 ** rng.uniform(-3, 0)
        l = np.r_[np.ones(k), np.full(n - k, u)]
        l = l * np.exp(rng.uniform(0, 0.1) * rng.standard_normal(n))
    l = np.maximum(l, 1e-12 * l.max())
    return np.sort(l / l.sum())[::-1]


def comprobar_espectro(por_n=1200, semilla=2):
    """Cuenta violaciones del teorema de amplificación, mayorización y rango."""
    rng = np.random.default_rng(semilla)
    resultado = {}
    for lazos in (True, False):
        print("-- todos los pares" if lazos else
              "-- sin lazos, Σ0 diagonal (cota 2k ≥ n+1)")
        for n in range(2 if lazos else 3, 13):
            v = dict(decreciente=0, razon=0, parciales=0, normas=0, extremos=0,
                     rango=0, kkt=0)
            singulares, kmin, margen = 0, n, np.inf
            for r in range(por_n):
                l = espectro_aleatorio(n, rng, r % 6)
                x, k, f, holgura = optimo_kkt(l, lazos)
                h = matriz_kkt(l, lazos) @ x
                v["kkt"] += bool(h.min() < f * (1 - 1e-8) or x.min() < 0)
                y = x / l
                distintos = l[:-1] > l[1:] * (1 + 1e-6)
                v["decreciente"] += bool(np.any(np.diff(x) > 1e-10))
                vivos = distintos & (x[1:] > 0)
                if vivos.any():
                    rel = (y[:-1] - y[1:])[vivos] / y[:-1][vivos]
                    margen = min(margen, rel.min())
                    v["razon"] += bool(rel.min() <= -1e-9)
                # sumas parciales por las colas, para no perder precisión
                cola_x = np.cumsum(x[::-1])[::-1][1:]
                cola_l = np.cumsum(l[::-1])[::-1][1:]
                v["parciales"] += bool(np.any(cola_x > cola_l + 1e-12))
                v["normas"] += bool(x @ x - l @ l - (x - l) @ (x - l) < -1e-12)
                if l[0] > l[-1] * (1 + 1e-6):
                    v["extremos"] += not (cola_x[0] < cola_l[0]
                                          and x[-1] < l[-1])
                if k < n:
                    singulares += 1
                    v["rango"] += 2 * k < n + (2 if lazos else 1)
                kmin = min(kmin, k)
            resultado[(lazos, n)] = dict(v, singulares=singulares, kmin=kmin)
            print(f"n={n}: {por_n} espectros | violaciones: decreciente "
                  f"{v['decreciente']}, razón {v['razon']}, sumas parciales "
                  f"{v['parciales']}, normas {v['normas']}, extremos "
                  f"{v['extremos']}, rango {v['rango']}, KKT {v['kkt']} | "
                  f"singulares {singulares} | mín k {kmin}, mín k/n "
                  f"{kmin / n:.3f} | mín (y_a−y_b)/y_a {margen:.1e}")
    print("Tolerancias: decreciente 1e-10; razón (y_a−y_b)/y_a > −1e-9 para "
          "λ_a > λ_b(1+1e-6); sumas y normas 1e-12; KKT relativo 1e-8.")
    return resultado


def _indicadores(l):
    """(min z/max z, min w/max|w|) con z = A⁻¹1 y w = z/λ²."""
    z = _resolver_unos(matriz_kkt(l))
    w = z / l ** 2
    return z.min() / np.abs(z).max(), w.min() / np.abs(w).max()


def buscar_singular_n4(aleatorios=40000, arranques=300, semilla=3):
    """Busca un espectro con óptimo singular, n = 4 (y n = 5 como control)."""
    salida = {}
    for n in (4, 5):
        rng = np.random.default_rng(semilla + n)

        def espectro(t):
            l = np.exp(np.r_[0.0, np.clip(t, -12, 0)])
            return l / l.sum()

        def objetivo(t):
            return _indicadores(espectro(t))[1]

        puntos = [rng.uniform(-s, 0, n - 1)
                  for s in (0.5, 2, 5, 12) for _ in range(aleatorios // 4)]
        valores = np.array([objetivo(t) for t in puntos])
        min_z = min(_indicadores(espectro(t))[0] for t in puntos)
        mejor = valores.min()
        mejor_t = puntos[int(valores.argmin())]
        for i in np.argsort(valores)[:arranques]:
            r = minimize(objetivo, puntos[i], method="Nelder-Mead",
                         options={"xatol": 1e-10, "fatol": 1e-12,
                                  "maxiter": 1500})
            min_z = min(min_z, _indicadores(espectro(r.x))[0])
            if r.fun < mejor:
                mejor, mejor_t = r.fun, r.x
        l = np.sort(espectro(mejor_t))[::-1]
        salida[n] = (min_z, mejor, l)
        print(f"n={n}: {len(puntos)} espectros + {arranques} Nelder–Mead "
              f"(log λ en [−12,0]) | mín (min z/max z) {min_z:.3e} | "
              f"mín (min w/max|w|), w=z/λ², {mejor:.6f} | en λ = "
              f"{np.array2string(l, precision=4)} | soporte "
              f"{optimo_kkt(l)[1]} | "
              f"{'HAY óptimo singular' if mejor < 0 else 'no se halló singular'}")
    print("Nota: min z/max z tiende a 0⁺ con solo separar el espectro "
          "(z ≈ cte·λ²); el indicador informativo es el de w = z/λ².")
    return salida


def dos_niveles(n, r, lazos=True):
    """x*_n/x*_1 con λ_1=…=λ_{n−1}=a > λ_n=b y r = b/a (a = 1)."""
    if not lazos:
        return max(0.0, (1 + r) ** 2 / 2 - 1)
    c = (n - 2) / (1 + r) ** 2
    return max(0.0, (n / 2 - c) / (1 / r ** 2 + c))


def _espectro_dos_niveles(n, r):
    l = np.r_[np.ones(n - 1), r]
    return l / l.sum()


def comprobar_dos_niveles():
    """Fórmula de dos niveles contra optimo_kkt y umbrales de singularidad."""
    for lazos in (True, False):
        for n in (2, 3, 5, 10, 46):
            if not lazos and n < 3:
                continue
            error = 0.0
            for r in (1e-3, 0.05, 0.09, 0.1, 0.3, 0.38, 0.39, 0.414, 0.415,
                      0.5, 0.9, 0.999):
                x = optimo_kkt(_espectro_dos_niveles(n, r), lazos)[0]
                error = max(error, abs(x[-1] / x[0] - dos_niveles(n, r, lazos)))
            red = "todos los pares" if lazos else "sin lazos"
            if lazos and 2 * (n - 2) <= n:
                texto = "sin umbral (no hay singularidad)"
            else:
                u = np.sqrt(2 * (n - 2) / n) - 1 if lazos else RAIZ2 - 1
                k = [optimo_kkt(_espectro_dos_niveles(n, u * (1 + d)), lazos)[1]
                     for d in (-1e-6, 1e-6)]
                texto = (f"umbral r* = {u:.6f} | soporte en r*(1−1e-6): {k[0]},"
                         f" en r*(1+1e-6): {k[1]}")
            print(f"{red}, n={n}: máx|fórmula − KKT| en 12 valores de r "
                  f"{error:.1e} | {texto}")


def comprobar_espectro_separado():
    """x*_k/λ_k² se iguala cuando el espectro se separa (λ_k ∝ ε^{k−1})."""
    for n in (4, 6):
        for eps in (1e-1, 1e-2, 1e-3):
            l = eps ** np.arange(n)
            l /= l.sum()
            x, k, _, _ = optimo_kkt(l)
            w = x / l ** 2
            print(f"n={n} ε={eps:g}: soporte {k} | máx_k "
                  f"|(x_k/λ_k²)/(x_1/λ_1²) − 1| = "
                  f"{np.abs(w / w[0] - 1).max():.3e}")


# --------------------------------------------- lemas y teoremas en redes

def _identificada(n, aristas):
    T = tensor_red(n, aristas)
    A = T.reshape(-1, T.shape[2])
    return np.linalg.matrix_rank(A) == A.shape[1]


def comprobar_jacobiano(semilla=4):
    """Lema del gradiente y la concavidad del jacobiano."""
    rng = np.random.default_rng(semilla)
    for nombre, n, aristas in redes_prueba():
        dE = len(aristas)
        e = dict.fromkeys(("grad", "euler", "gI", "seg", "signos", "diag"), 0.0)
        concava = True
        for _ in range(5):
            S = covarianza_aleatoria(n, rng)
            G = gradiente_jacobiano(S, n, aristas)
            P = base_red(n, completa_lazos(n))
            paso = 1e-5 * np.linalg.eigvalsh(S)[0]
            num = np.array([(logdet_red(S + paso * E, n, aristas, 0)
                             - logdet_red(S - paso * E, n, aristas, 0))
                            / (2 * paso) for E in P])
            e["grad"] = max(e["grad"], np.linalg.norm(matriz(num, n) - G)
                            / np.linalg.norm(G))
            e["euler"] = max(e["euler"], abs(np.sum(G * S) - dE))
            H = simetrica(n, rng)
            H /= np.linalg.norm(H)
            w, V = np.linalg.eigh(operador_red(S, n, aristas))
            R = (V / np.sqrt(w)) @ V.T
            seg = -np.linalg.norm(R @ operador_red(H, n, aristas) @ R) ** 2
            h = 1e-3 * np.linalg.eigvalsh(S)[0]
            f = [logdet_red(S + d * H, n, aristas, 0) for d in (-h, 0, h)]
            e["seg"] = max(e["seg"], abs((f[0] - 2 * f[1] + f[2]) / h ** 2 - seg)
                           / abs(seg))
            concava &= seg < 0
            J = np.diag(rng.choice([-1.0, 1.0], n))
            e["signos"] = max(e["signos"], abs(
                logdet_red(J @ S @ J, n, aristas, 0) - f[1]))
            s = rng.dirichlet(np.full(n, 2.0))
            prod = np.prod([s[i] + s[j] for i, j in aristas])
            det = np.linalg.det(operador_red(np.diag(s), n, aristas))
            g = np.zeros(n)
            for i, j in aristas:
                g[i] += 1 / (s[i] + s[j])
                g[j] += 1 / (s[i] + s[j])
            e["diag"] = max(e["diag"], abs(det / prod - 1), np.linalg.norm(
                gradiente_jacobiano(np.diag(s), n, aristas) - np.diag(g))
                / g.max())
        m = np.zeros(n)
        for i, j in aristas:
            m[i] += 1
            m[j] += 1
        e["gI"] = np.linalg.norm(gradiente_jacobiano(np.eye(n) / n, n, aristas)
                                 - n / 2 * np.diag(m))
        print(f"{nombre} (d_E={dE}, N(E)={{0}}: {_identificada(n, aristas)}): grad "
              f"{e['grad']:.1e} | <∇φ_E(Σ),Σ>−d_E {e['euler']:.1e} | ∇φ_E(I/n) "
              f"{e['gI']:.1e} | 2ª deriv. (rel.) {e['seg']:.1e}, negativa "
              f"{concava} | signos {e['signos']:.1e} | diagonal {e['diag']:.1e}")


def comprobar_punto_consistencia(replicas=100, semilla=5):
    """Teorema del único punto de consistencia."""
    rng = np.random.default_rng(semilla)
    r17 = np.sqrt(17)
    for nombre, n, aristas in redes_prueba():
        dE = len(aristas)
        s = punto_consistencia(n, aristas)
        if nombre.startswith("completa"):
            esperado = np.full(n, 1 / n)
        elif nombre.startswith("triángulo"):
            esperado = np.array([(1 + r17) / 8, (7 - r17) / 16, (7 - r17) / 16])
        else:
            esperado = np.eye(n)[0]
        texto = (f"{nombre}: s° = {np.array2string(s, precision=6)} | error vs "
                 f"forma cerrada {np.abs(s - esperado).max():.1e}")
        if s.min() > 1e-8:
            So = np.diag(s)
            G = gradiente_jacobiano(So, n, aristas)
            S = limite_programa(So, n, aristas, forzar_sdp=True)
            texto += (f" | ‖∇φ_E(Σ°)−d_E I‖ {np.linalg.norm(G - dE*np.eye(n)):.1e}"
                      f" | ‖Σ*(Σ°)−Σ°‖ (programa) {np.linalg.norm(S - So):.1e}")
        else:
            dets = []
            for _ in range(20000):
                S = covarianza_aleatoria(n, rng, gl=int(rng.integers(1, n + 3)))
                dets.append(np.linalg.det(operador_red(S, n, aristas)))
            det0 = np.linalg.det(operador_red(np.diag(s), n, aristas))
            texto += (f" | Σ° no existe (s° en el borde) | det L(e0) "
                      f"{det0:.6f}, máx det L en 20000 Σ aleatorias "
                      f"{max(dets):.6f} (cota 2)")
        dist = []
        for _ in range(replicas):
            S0 = covarianza_aleatoria(n, rng)
            dist.append(np.linalg.norm(limite_programa(S0, n, aristas) - S0))
        texto += (f" | mín‖Σ*(Σ0)−Σ0‖ en {replicas} Σ0 aleatorias "
                  f"{min(dist):.3e}")
        S0 = np.eye(n) / n
        d0 = np.linalg.norm(limite_programa(S0, n, aristas) - S0)
        texto += f" | ‖Σ*(I/n)−I/n‖ {d0:.3e}"
        print(texto)


def log_lambda(Sigma, Q, m, n, aristas):
    """log Λ_T = log det L_Σ − (d_E/2) log S_T(Σ)."""
    s = coordenadas(Sigma)
    ld = logdet_red(Sigma, n, aristas)
    if np.isinf(ld):
        return -np.inf
    return ld - len(aristas) / 2 * np.log(m * (s @ Q @ s))


def maximizar_lambda(Q, m, n, aristas, inicios):
    """BFGS sobre Y, con Σ = YYᵀ/‖Y‖²; devuelve el mejor (Σ, log Λ)."""
    T = tensor_red(n, aristas)
    P = base_red(n, completa_lazos(n))
    dE = len(aristas)

    def f(y):
        Y = y.reshape(n, n)
        S = Y @ Y.T
        s = np.einsum("aij,ij->a", P, S)
        L = T @ s
        w, V = np.linalg.eigh(L)
        if w[0] <= 1e-14 * w[-1]:
            return 1e30, np.zeros_like(y)
        Qs = Q @ s
        valor = np.sum(np.log(w)) - dE / 2 * np.log(m * (s @ Qs))
        g = np.einsum("gea,ge->a", T, (V / w) @ V.T) - dE * Qs / (s @ Qs)
        G = np.einsum("a,aij->ij", g, P)
        return -valor, -(2 * G @ Y).ravel()

    mejor = (None, -np.inf)
    for S0 in inicios:
        w, V = np.linalg.eigh(S0)
        y0 = ((V * np.sqrt(np.clip(w, 0, None))) @ V.T).ravel()
        r = minimize(f, y0, jac=True, method="BFGS",
                     options={"gtol": 1e-9, "maxiter": 1000})
        Y = r.x.reshape(n, n)
        S = Y @ Y.T / np.sum(Y ** 2)
        valor = log_lambda(S, Q, m, n, aristas)
        if np.isinf(valor) and r.fun < 1e29:
            valor = -r.fun
        if valor > mejor[1]:
            mejor = (S, valor)
    return mejor


def _inicios(St, n, rng):
    """I/n, Σ̃ perturbada y dos Σ aleatorias."""
    return [np.eye(n) / n, 0.95 * St + 0.05 * covarianza_aleatoria(n, rng),
            covarianza_aleatoria(n, rng), covarianza_aleatoria(n, rng)]


def comprobar_jacobiano_menor(replicas=200, muestras=20, semilla=6):
    """Teorema: el programa reduce el jacobiano (población y muestra)."""
    rng = np.random.default_rng(semilla)
    for nombre, n, aristas in redes_prueba():
        razon = 0.0
        MAL_CONDICIONADAS.clear()
        for r in range(replicas):
            S0 = covarianza_aleatoria(n, rng, gl=n + 2 * (r % 3))
            S = limite_programa(S0, n, aristas)
            det0 = np.linalg.det(operador_red(S0, n, aristas))
            razon = max(razon,
                        np.linalg.det(operador_red(S, n, aristas)) / det0)
        for cond, resuelto in MAL_CONDICIONADAS:
            print(f"  aviso {nombre}: cond(Q_0) = {cond:.1e} > 1e10; " + (
                "Σ* recalculada a 50 dígitos" if resuelto else
                "Σ♯ no es PSD: Σ* sale del programa en doble precisión"))
        usados, violan, minimo = 0, 0, np.inf
        dE = len(aristas)
        for r in range(muestras):
            m = (dE, 2 * dE, 50)[r % 3]
            S0 = covarianza_aleatoria(n, rng)
            Q = forma_desde_momento(
                muestra_momento(S0, n, aristas, m, rng), n, aristas)
            St = minimo_en_theta(Q, n)
            Lt = log_lambda(St, Q, m, n, aristas)
            Sh = maximizar_lambda(Q, m, n, aristas, _inicios(St, n, rng))[0]
            dt = np.linalg.det(operador_red(St, n, aristas))
            puntos = [Sh] + [a * Sh + (1 - a) * St
                             for a in (0.1, 0.3, 0.5, 0.7, 0.9)]
            puntos += [covarianza_aleatoria(n, rng) for _ in range(20)]
            for S in puntos:
                if log_lambda(S, Q, m, n, aristas) >= Lt:
                    cociente = (np.linalg.det(operador_red(S, n, aristas))
                                / max(dt, 1e-300))
                    usados += 1
                    minimo = min(minimo, cociente)
                    violan += cociente < 1 - 1e-8
        print(f"{nombre}: (a) máx det L(Σ*)/det L(Σ0) en {replicas} Σ0 = "
              f"{razon:.6f} | (b) {muestras} muestras, {usados} puntos con "
              f"Λ ≥ Λ(Σ̃): violaciones {violan} (tol. 1e-8), mín cociente "
              f"det {minimo:.4g}")


# ------------------------------------------------------ sin lazos

def comprobar_sin_lazos_diagonal(semilla=7):
    """Corolario de la red completa sin lazos con Σ0 diagonal."""
    rng = np.random.default_rng(semilla)
    for n in (3, 4, 5):
        aristas = completa_sin_lazos(n)
        error_q, error_s = 0.0, 0.0
        for r in range(10):
            s = rng.dirichlet(np.full(n, 1.0 if r % 2 else 3.0))
            Q = forma_limite(np.diag(s), n, aristas)
            c = 1 / (s[:, None] + s[None, :]) ** 2
            for _ in range(20):
                S = simetrica(n, rng)
                f = sum((S[i, i] + S[j, j]) ** 2 * c[i, j] for i, j in aristas)
                for a, b in aristas:
                    f += S[a, b] ** 2 * sum(c[a, k] + c[b, k]
                                            for k in range(n) if k not in (a, b))
                q = coordenadas(S) @ Q @ coordenadas(S)
                error_q = max(error_q, abs(q - f) / q)
            x = optimo_kkt(s, lazos=False)[0]
            S = minimo_en_theta(Q, n, forzar_sdp=True)
            error_s = max(error_s, np.linalg.norm(S - np.diag(x)))
        print(f"n={n}: 10 s, 200 Σ | error relativo máx. de q0 vs fórmula "
              f"{error_q:.1e} | máx‖Σ*(programa) − diag(x* KKT)‖_F {error_s:.1e}")
    s = np.array([5, 5, 2]) / 12
    x, k, _, holgura = optimo_kkt(s, lazos=False)
    S = limite_programa(np.diag(s), 3, completa_sin_lazos(3), forzar_sdp=True)
    print(f"Σ0 = diag(5,5,2)/12: x* KKT = {x} (soporte {k}, holgura "
          f"{holgura:.3e}) | programa diag = {np.diag(S)}, fuera de diagonal "
          f"máx {np.abs(S - np.diag(np.diag(S))).max():.1e}")


def _sigma0_no_diagonal(n, r, rng):
    """Alterna Wishart y espectro geométrico de razón 3, 10 o 100."""
    if r % 4 == 0:
        return covarianza_aleatoria(n, rng, gl=n)
    l = np.geomspace((3, 10, 100)[r % 4 - 1], 1, n)
    return con_espectro(l / l.sum(), rng)


def comprobar_sin_lazos_no_diagonal(replicas=40, semilla=8, grande=True):
    """Red completa sin lazos con Σ0 no diagonal: rango y mayorización."""
    rng = np.random.default_rng(semilla)
    for n in (4, 5, 6, 8):
        aristas = completa_sin_lazos(n)
        singulares, mayoriza, conm, peor = 0, 0, 0.0, np.inf
        RESIDUOS_KKT.clear()
        familias = [0, 0, 0, 0]
        for r in range(replicas):
            S0 = _sigma0_no_diagonal(n, r, rng)
            S = limite_programa(S0, n, aristas)
            w, w0 = (np.linalg.eigvalsh(M)[::-1] for M in (S, S0))
            margen = np.min(np.cumsum(w - w0)[:-1])
            peor = min(peor, margen)
            singulares += w[-1] < 1e-8
            familias[r % 4] += w[-1] < 1e-8
            mayoriza += margen >= -1e-8
            conm = max(conm, np.linalg.norm(S @ S0 - S0 @ S))
        print(f"n={n}: {replicas} Σ0 no diagonales | Σ* singular (λmin<1e-8) en "
              f"{singulares} (por familia de {replicas // 4}: Wishart "
              f"{familias[0]}, razón 3 {familias[1]}, razón 10 {familias[2]}, "
              f"razón 100 {familias[3]}) | Σ* mayoriza a Σ0 en {mayoriza}/{replicas} (tol. "
              f"1e-8; menor suma parcial de diferencias {peor:.2e}) | máx"
              f"‖Σ*Σ0−Σ0Σ*‖_F {conm:.3e} | programas resueltos "
              f"{len(RESIDUOS_KKT)}, peor residuo KKT "
              f"{max(RESIDUOS_KKT, default=0):.1e}")
    if grande:
        _caso_grande(46, 10, rng)


def _proyectar_spectraplex(S):
    """Proyección de Frobenius sobre {Σ ⪰ 0, tr Σ = 1}."""
    w, V = np.linalg.eigh((S + S.T) / 2)
    u = np.sort(w)[::-1]
    acum = (np.cumsum(u) - 1) / np.arange(1, len(u) + 1)
    w = np.clip(w - acum[u > acum][-1], 0, None)
    return (V * w) @ V.T


def _caso_grande(n, razon, rng):
    """n = 46: Q0 por columnas con operadores dispersos; gradiente proyectado."""
    inicio = time.time()
    l = np.geomspace(razon, 1, n)
    S0 = con_espectro(l / l.sum(), rng)
    inv = np.linalg.inv(operador(S0))
    C0 = inv @ inv
    pares = completa_lazos(n)
    P = np.zeros((len(pares), n * n))
    for a, (i, j) in enumerate(pares):
        P[a, i * n + j] = P[a, j * n + i] = 1.0 if i == j else 1 / RAIZ2
    P = sparse.csr_matrix(P)
    ops = [sparse.csr_matrix(operador(P[a].toarray().reshape(n, n)))
           for a in range(len(pares))]
    M = sparse.vstack([o.reshape((1, o.shape[0] ** 2)) for o in ops]).tocsr()
    Q = np.empty((len(pares), len(pares)))
    for b, o in enumerate(ops):
        Q[:, b] = M @ (o @ C0).ravel()
    Q = (Q + Q.T) / 2
    w = np.linalg.eigvalsh(Q)
    identidad = P @ np.eye(n).ravel()
    s = np.linalg.solve(Q, identidad)
    S = (P.T @ (s / (identidad @ s))).reshape(n, n)
    minimo = np.linalg.eigvalsh(S)[0]
    texto = f"Σ♯ tiene λmin {minimo:.2e}"
    iteraciones = 0
    if minimo < 0:
        X = Y = _proyectar_spectraplex(S)
        t = 1.0
        for iteraciones in range(1, 20001):
            g = (P.T @ (Q @ (P @ Y.ravel()))).reshape(n, n)
            Z = _proyectar_spectraplex(Y - g / w[-1])
            if np.sum((Y - Z) * (Z - X)) > 0:
                t = 1.0
            t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
            Y = Z + (t - 1) / t2 * (Z - X)
            cambio = np.linalg.norm(Z - X)
            X, t = Z, t2
            if cambio < 1e-13:
                break
        S = X
        texto += f", se usa gradiente proyectado acelerado ({iteraciones} it.)"
    s = P @ S.ravel()
    Psi = (P.T @ (Q @ s)).reshape(n, n) - (s @ Q @ s) * np.eye(n)
    res = max(-np.linalg.eigvalsh(Psi)[0], np.linalg.norm(Psi @ S), 0) / w[-1]
    v, v0 = (np.linalg.eigvalsh(A)[::-1] for A in (S, S0))
    margen = np.min(np.cumsum(v - v0)[:-1])
    print(f"n={n}, espectro geométrico de razón {razon}, vectores propios "
          f"aleatorios: {texto} | residuo KKT {res:.1e} | cond(Q0) "
          f"{w[-1] / w[0]:.2e} | Σ* valores propios máx {v[0]:.4e}, mín "
          f"{v[-1]:.4e}, nulos (<1e-8) {int(np.sum(v < 1e-8))} | mayoriza "
          f"{bool(margen >= -1e-8)} (menor suma parcial {margen:.2e}) | "
          f"‖Σ*Σ0−Σ0Σ*‖_F {np.linalg.norm(S @ S0 - S0 @ S):.3e} | "
          f"{time.time() - inicio:.0f} s")


# ---------------------------------------------------------- asintótica

def _traza_nula(n, rng):
    H = simetrica(n, rng)
    H -= np.trace(H) / n * np.eye(n)
    return H / np.linalg.norm(H)


def comprobar_duplicacion(semilla=9):
    """Σ*(I/n + εH) ≈ I/n + 2εH en las redes completas."""
    rng = np.random.default_rng(semilla)
    for lazos in (True, False):
        for n in (4, 5):
            aristas = (completa_lazos if lazos else completa_sin_lazos)(n)
            H = _traza_nula(n, rng)
            errores = []
            for eps in (1e-2, 1e-3, 1e-4):
                S = limite_programa(np.eye(n) / n + eps * H, n, aristas)
                errores.append(np.linalg.norm(
                    (S - np.eye(n) / n) / eps - 2 * H))
            red = "con lazos" if lazos else "sin lazos"
            print(f"completa {red} n={n}: ‖(Σ*−I/n)/ε − 2H‖_F para ε=1e-2, "
                  f"1e-3, 1e-4: " + ", ".join(f"{e:.3e}" for e in errores))


def _isserlis(Ms, C):
    """Cov(dᵀM_a d, dᵀM_b d) = 2 tr(M_a C M_b C), con M simétricas."""
    MC = Ms @ C
    return 2 * np.einsum("aij,bji->ab", MC, MC, optimize=True)


def casos_asintotica():
    H = _traza_nula(3, np.random.default_rng(10))
    return [
        ("sin lazos n=3, Σ0 = I/3 + 0,05H", completa_sin_lazos(3),
         np.eye(3) / 3 + 0.05 * H),
        ("sin lazos n=3, Σ0 = diag(5,5,2)/12", completa_sin_lazos(3),
         np.diag([5, 5, 2]) / 12),
        ("con lazos n=3, Σ0 aleatoria", completa_lazos(3),
         covarianza_aleatoria(3, np.random.default_rng(11), gl=8)),
    ]


def comprobar_asintotica(replicas=20, replicas_ley=2000, semilla=12):
    """Cota de estabilidad, tasa y ley límite."""
    rng = np.random.default_rng(semilla)
    n = 3
    for nombre, aristas, S0 in casos_asintotica():
        T = tensor_red(n, aristas)
        Q0 = forma_limite(S0, n, aristas)
        rho = np.linalg.eigvalsh(Q0)[0]
        S = minimo_en_theta(Q0, n)
        s = coordenadas(S)
        C = segundo_momento(S0, n, aristas)
        N = len(Q0)
        M = np.einsum("gea,gfb->abef", T, T)
        M = (M + M.transpose(0, 1, 3, 2)) / 2
        MC = M @ C
        C0 = 2 * np.einsum("abij,abji->", MC, MC, optimize=True)
        print(f"-- {nombre}: ϱ0 = {rho:.4g}, λmin(Σ*) = "
              f"{np.linalg.eigvalsh(S)[0]:.3e}, C_0 = {C0:.4g}, cota "
              f"C_0/ϱ0² = {C0 / rho ** 2:.4g}")
        for m in (5, 20, 100, 1000, 5000):
            cocientes, errores = [], []
            for _ in range(replicas):
                Q = forma_desde_momento(
                    muestra_momento(S0, n, aristas, m, rng), n, aristas)
                St = minimo_en_theta(Q, n)
                d = np.linalg.norm(St - S)
                cocientes.append(d / (np.linalg.norm(Q - Q0, 2) / rho))
                errores.append(d ** 2)
            print(f"m={m}: {replicas} réplicas | máx ‖Σ̃−Σ*‖/(‖Q̂−Q0‖op/ϱ0) = "
                  f"{max(cocientes):.4f} | m·media‖Σ̃−Σ*‖² = "
                  f"{m * np.mean(errores):.4g}")
        if np.linalg.eigvalsh(S)[0] < 1e-6:
            print("Σ* singular: no se compara la ley límite (el teorema no la "
                  "caracteriza).")
            continue
        L = T @ s
        Ms = np.array([T[:, :, a].T @ L for a in range(N)])
        Ms = (Ms + Ms.transpose(0, 2, 1)) / 2
        cov_xi = _isserlis(Ms, C)
        media = np.einsum("aij,ji->a", Ms, C)
        Pi = np.eye(N) - np.outer(s, coordenadas(np.eye(n)))
        A = Pi @ np.linalg.inv(Q0)
        V = A @ cov_xi @ A.T
        m, muestras, programas = 2000, [], 0
        identidad = coordenadas(np.eye(n))
        for _ in range(replicas_ley):
            Q = forma_desde_momento(
                muestra_momento(S0, n, aristas, m, rng), n, aristas)
            x = np.linalg.solve(Q, identidad)
            x /= identidad @ x
            if np.linalg.eigvalsh(matriz(x, n))[0] < 0:
                x = coordenadas(minimo_en_theta(Q, n))
                programas += 1
            muestras.append(np.sqrt(m) * (x - s))
        emp = np.cov(np.array(muestras).T)
        print(f"E ξ1 − Q0σ*: {np.linalg.norm(media - Q0 @ s):.1e} | ley límite:"
              f" m={m}, {replicas_ley} réplicas ({programas} requirieron el "
              f"programa) | traza empírica {np.trace(emp):.5g}, teórica "
              f"{np.trace(V):.5g} | ‖emp−teo‖_F/‖teo‖_F = "
              f"{np.linalg.norm(emp - V) / np.linalg.norm(V):.3f}")
        for etiqueta, W in (("empírica", emp), ("teórica ", V)):
            print(f"  valores propios covarianza {etiqueta}: " + " ".join(
                f"{v:.4g}" for v in np.linalg.eigvalsh(W)[::-1]))


# ------------------------------------------------- programa vs verosimilitud

REDES_EMV = [("completa sin lazos n=3", 3, completa_sin_lazos(3)),
             ("completa sin lazos n=4", 4, completa_sin_lazos(4)),
             ("completa con lazos n=3", 3, completa_lazos(3)),
             ("triángulo con lazo en 1", 3, TRIANGULO_LAZO)]


def comprobar_diferencia_emv(replicas=20, semilla=13):
    """La solución del programa frente a la máxima verosimilitud extendida."""
    rng = np.random.default_rng(semilla)
    for nombre, n, aristas in REDES_EMV:
        dE = len(aristas)
        for m in sorted({2, 5, dE, 2 * dE, 50}):
            sing, sing_hat, infinitas, fallan, nulas = 0, 0, 0, 0, 0
            normas, normas_s, difs, L_sing = [], [], [], 0
            for _ in range(replicas):
                S0 = covarianza_aleatoria(n, rng)
                Q = forma_desde_momento(
                    muestra_momento(S0, n, aristas, m, rng), n, aristas)
                St = minimo_en_theta(Q, n)
                s = coordenadas(St)
                nulas += m * (s @ Q @ s) < 1e-10
                singular = np.linalg.eigvalsh(St)[0] < 1e-8
                sing += singular
                Lmin = np.linalg.eigvalsh(operador_red(St, n, aristas))[0]
                if Lmin > 1e-9:
                    G = gradiente_jacobiano(St, n, aristas)
                    v = np.linalg.norm((G - dE * np.eye(n)) @ St)
                    (normas_s if singular else normas).append(v)
                else:
                    L_sing += 1
                Sh, Lh = maximizar_lambda(Q, m, n, aristas, _inicios(St, n, rng))
                Lt = log_lambda(St, Q, m, n, aristas)
                sing_hat += np.linalg.eigvalsh(Sh)[0] < 1e-8
                if np.isinf(Lt):
                    infinitas += 1
                else:
                    difs.append(Lh - Lt)
                    fallan += Lh - Lt <= 1e-9
            minimo = lambda v: f"{min(v):.3e}" if v else "—"
            etapa = "m≥d_E" if m >= dE else "m<d_E"
            print(f"{nombre}, m={m} ({etapa}), {replicas} muestras: Σ̃ singulares"
                  f" {sing} | det L(Σ̃)=0 en {L_sing} | "
                  f"mín‖(∇φ_E(Σ̃)−d_E I)Σ̃‖: Σ̃≻0 "
                  f"{minimo(normas)}, Σ̃ singular {minimo(normas_s)} | mín Δlog Λ"
                  f" finita {minimo(difs)} (+inf en {infinitas}) | Δ≤1e-9 en "
                  f"{fallan} | Σ̂ singulares {sing_hat} | S_T(Σ̃)≈0 en {nulas}")
    print("-- demostración de (a): Ω = D R + R D en Σ°, con D = B_e y k fuera "
          "de e")
    for nombre, n, aristas in REDES_EMV:
        s = punto_consistencia(n, aristas)
        So = np.diag(s)
        B = base_red(n, aristas)
        L = operador_red(So, n, aristas)
        kk, err, minimo, casos = 0.0, 0.0, np.inf, 0
        for e, (i, j) in enumerate(aristas):
            R = np.einsum("g,gij->ij", L[:, e], B)
            N = B[e] @ R + R @ B[e]
            tr = 4 * np.trace(B[e] @ So @ B[e])
            err = max(err, abs(np.trace(N) - tr))
            minimo = min(minimo, np.trace(N))
            for k in set(range(n)) - {i, j}:
                kk = max(kk, abs(N[k, k]))
                casos += 1
        print(f"{nombre}: {casos} pares (e,k) | máx|Ω_kk| {kk:.1e} | máx|tr Ω − "
              f"4tr(B_e Σ° B_e)| {err:.1e} | mín tr Ω {minimo:.4f}")


def comprobar_corrango(n=46, semilla=14):
    """L_Σ singular en la red sin lazos cuando c(c+1)/2 > n."""
    rng = np.random.default_rng(semilla)
    for c in (9, 10):
        for r in range(3):
            l = rng.uniform(0.5, 1.5, n - c)
            V = np.linalg.qr(rng.standard_normal((n, n)))[0][:, :n - c]
            S = (V * (l / l.sum())) @ V.T
            w = np.linalg.eigvalsh(operador(S))
            print(f"n={n}, núcleo c={c} (c(c+1)/2={c * (c + 1) // 2}), Σ #{r + 1}"
                  f": λmin(L_Σ) = {w[0]:.3e} | valores propios |η|<1e-12: "
                  f"{int(np.sum(np.abs(w) < 1e-12))} | L_Σ {len(w)}×{len(w)}")


# ------------------------------------------------- aritmética racional exacta

def _operador_racional(S):
    """Matriz exacta de L_S en la red completa sin lazos, base E_kl + E_lk."""
    n = len(S)
    pares = [(i, j) for i in range(n) for j in range(i + 1, n)]
    d = lambda a, b: 1 if a == b else 0
    return [[d(i, k) * S[j][l] + d(i, l) * S[j][k] + d(j, k) * S[i][l]
             + d(j, l) * S[i][k] for k, l in pares] for i, j in pares]


def _producto(A, B):
    return [[sum(a * b for a, b in zip(fila, col)) for col in zip(*B)]
            for fila in A]


def _resolver_racional(A, B):
    """Solución exacta de A X = B por eliminación de Gauss con fracciones."""
    n = len(A)
    M = [[Fraction(v) for v in A[i]] + [Fraction(v) for v in B[i]]
         for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        M[c] = [v / M[c][c] for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                M[r] = [v - M[r][c] * w for v, w in zip(M[r], M[c])]
    return [fila[n:] for fila in M]


def limite_racional_sin_lazos(Sigma0):
    """Σ♯ exacta (fracciones) en la red completa sin lazos.

    Resuelve Q_0 Σ = ν I con tr Σ = 1. Si Σ♯ es definida positiva (menores
    principales positivos), es el límite Σ* del programa.
    """
    n = len(Sigma0)
    S0 = [[Fraction(v) for v in fila] for fila in Sigma0]
    L0 = _operador_racional(S0)
    p = len(L0)
    unidad = [[Fraction(int(i == j)) for j in range(p)] for i in range(p)]
    inversa = _resolver_racional(L0, unidad)
    C = _producto(inversa, inversa)
    base = []
    for i in range(n):
        for j in range(i, n):
            K = [[Fraction(0)] * n for _ in range(n)]
            K[i][j] = K[j][i] = Fraction(1)
            base.append(K)
    ops = [_operador_racional(K) for K in base]
    traza = lambda A: sum(A[i][i] for i in range(len(A)))
    CM = [_producto(C, M) for M in ops]
    N = len(base)
    A = [[traza(_producto(ops[a], CM[b])) for b in range(N)] + [-traza(base[a])]
         for a in range(N)]
    A.append([traza(K) for K in base] + [Fraction(0)])
    sol = _resolver_racional(A, [[0]] * N + [[1]])
    S = [[Fraction(0)] * n for _ in range(n)]
    for coef, K in zip(sol, base):
        for i in range(n):
            for j in range(n):
                S[i][j] += coef[0] * K[i][j]
    return S


def _menores_positivos(S):
    """Criterio de Sylvester exacto."""
    for k in range(1, len(S) + 1):
        M = [[Fraction(v) for v in fila[:k]] for fila in S[:k]]
        det = Fraction(1)
        for c in range(k):
            if M[c][c] == 0:
                return False
            det *= M[c][c]
            for r in range(c + 1, k):
                f = M[r][c] / M[c][c]
                M[r] = [v - f * w for v, w in zip(M[r], M[c])]
        if det <= 0:
            return False
    return True


CONTRAEJEMPLO = [[Fraction(v, 301) for v in fila] for fila in
                 ([100, 60, 60, 0], [60, 100, 60, 0], [60, 60, 100, 0],
                  [0, 0, 0, 1])]


def contraejemplo_mayorizacion():
    """Sin lazos y Σ0 no diagonal: el espectro de Σ* puede no mayorizar al de Σ0.

    n = 4, tres agentes de varianza 100/301 y covarianza 60/301 y un cuarto
    agente no correlacionado de varianza 1/301. Todo el cálculo de Σ* es exacto.
    """
    S = limite_racional_sin_lazos(CONTRAEJEMPLO)
    positiva = _menores_positivos(S)
    print("Σ0 = (1/301)·[[100,60,60,0],[60,100,60,0],[60,60,100,0],[0,0,0,1]]"
          " (red completa sin lazos, n = 4)")
    print(f"Σ♯ exacta: diagonal {S[0][0]}, {S[1][1]}, {S[2][2]}, {S[3][3]} | "
          f"covarianzas 12, 13, 23: {S[0][1]}, {S[0][2]}, {S[1][2]} | "
          f"covarianzas con el agente 4: {S[0][3]}, {S[1][3]}, {S[2][3]} | "
          f"traza {sum(S[i][i] for i in range(4))}")
    print(f"Σ♯ definida positiva (menores principales exactos): {positiva}, "
          "luego Σ* = Σ♯")
    F0 = np.array([[float(v) for v in fila] for fila in CONTRAEJEMPLO])
    F = np.array([[float(v) for v in fila] for fila in S])
    w0, w = np.linalg.eigvalsh(F0)[::-1], np.linalg.eigvalsh(F)[::-1]
    print("valores propios de Σ0:", " ".join(f"{v:.5f}" for v in w0),
          "| de Σ*:", " ".join(f"{v:.5f}" for v in w))
    print("sumas parciales de Σ* menos las de Σ0 (m = 1, 2, 3):",
          " ".join(f"{v:+.5f}" for v in np.cumsum(w - w0)[:-1]),
          "| la tercera es negativa: no hay mayorización")
    print(f"menor valor propio: Σ0 {CONTRAEJEMPLO[3][3]} = {w0[-1]:.5f} | Σ* "
          f"{S[3][3]} = {w[-1]:.5f} (aumenta) | razón de varianzas agente 1 / "
          f"agente 4: Σ0 {float(CONTRAEJEMPLO[0][0] / CONTRAEJEMPLO[3][3]):.1f}, "
          f"Σ* {float(S[0][0] / S[3][3]):.2f}")
    aristas = completa_sin_lazos(4)
    d0 = np.linalg.det(operador_red(F0, 4, aristas))
    d1 = np.linalg.det(operador_red(F, 4, aristas))
    Q = forma_limite(F0, 4, aristas)
    print(f"det L(Σ0) = {d0:.4e} | det L(Σ*) = {d1:.4e} (el jacobiano sí baja) | "
          f"residuo KKT relativo de Σ* en doble precisión {residuo_kkt(Q, F):.1e}")
    return S


def comprobar_identidad_n4():
    """Identidad polinomial de la demostración de Σ* ≻ 0 con n = 4.

    (1−t)(t+u)²(1+u)² + t²(3+t)(1+u)² − (1+3t)(t+u)² = (1−t)(u⁴ + 2(1+t)u³ + 3t²).
    Ambos lados tienen grado ≤ 3 en t y ≤ 4 en u: la igualdad en una malla de
    5 × 6 enteros, en aritmética entera, la prueba como identidad.
    """
    fallas = 0
    for t in range(5):
        for u in range(6):
            izq = ((1 - t) * (t + u) ** 2 * (1 + u) ** 2
                   + t ** 2 * (3 + t) * (1 + u) ** 2 - (1 + 3 * t) * (t + u) ** 2)
            der = (1 - t) * (u ** 4 + 2 * (1 + t) * u ** 3 + 3 * t ** 2)
            fallas += izq != der
    print(f"identidad en la malla t = 0..4, u = 0..5 (aritmética entera): "
          f"{30 - fallas}/30 coinciden")
    rng = np.random.default_rng(15)
    peor, soporte_min = np.inf, 4
    for _ in range(20000):
        l = np.sort(np.exp(rng.uniform(-8, 0, 4)))[::-1]
        l /= l.sum()
        x, k, _, _ = optimo_kkt(l)
        soporte_min = min(soporte_min, k)
        for i in range(3):
            for j in range(i + 1, 4):
                t = l[j] / l[i]
                if t < 1 - 1e-9 and x[j] > 0:
                    R = (1 + 3 * t) / (t ** 2 * (3 + t))
                    peor = min(peor, x[i] / x[j] / R)
    print(f"20000 espectros con n = 4: soporte mínimo {soporte_min} | mín de "
          f"(x*_i/x*_j)/R(t), R(t) = (1+3t)/(t²(3+t)), t = λ_j/λ_i < 1: "
          f"{peor:.6f} (la demostración usa que es ≥ 1)")
    return fallas


# ------------------------- criterio del gradiente y máxima verosimilitud

CADENA = [(0, 1), (1, 2)]                    # tres agentes sin lazos: N(E) ≠ {0}
BIPARTITA = [(0, 2), (0, 3), (1, 2), (1, 3)]  # K_{2,2}: N(E) ≠ {0}


def cota_gradiente(Sigma0, n, aristas):
    """(d_E − g_min, β0, cota explícita, Q_0), con σ0 = 1.

    g_min es el menor valor propio de ∇φ_E(Σ0), β0 = (d_E − g_min)/(√5 ‖Q_0‖op)
    y la cota explícita es λmin(Σ0)² (1 − g_min/d_E)/√5.
    """
    dE = len(aristas)
    Q = forma_limite(Sigma0, n, aristas)
    gmin = np.linalg.eigvalsh(gradiente_jacobiano(Sigma0, n, aristas))[0]
    beta = (dE - gmin) / (np.sqrt(5) * np.linalg.norm(Q, 2))
    explicita = (np.linalg.eigvalsh(Sigma0)[0] ** 2 / np.sqrt(5)
                 * (1 - gmin / dE))
    return dE - gmin, beta, explicita, Q


def distancia_a_minimizadores(Sigma0, Q, n):
    """Distancia de Σ0 al conjunto de minimizadores de <Σ,QΣ> en Θ̄.

    Dos minimizadores difieren en un elemento del núcleo de Q, de modo que el
    conjunto es {Σ ∈ Θ̄ : V'σ = V'σ'}, con V una base de la imagen de Q y σ' las
    coordenadas de un minimizador.
    """
    w, V = np.linalg.eigh(Q)
    V = V[:, w > 1e-10 * w[-1]]
    if V.shape[1] == len(Q):
        return np.linalg.norm(minimo_en_theta(Q, n, forzar_sdp=True) - Sigma0)
    objetivo = V.T @ coordenadas(minimo_en_theta(Q, n, forzar_sdp=True))
    P = base_red(n, completa_lazos(n)).reshape(len(Q), -1)
    X = cp.Variable((n, n), PSD=True)
    problema = cp.Problem(
        cp.Minimize(cp.sum_squares(X - Sigma0)),
        [cp.trace(X) == 1, V.T @ (P @ cp.vec(X, order="C")) == objetivo])
    # tolerancias por defecto: la distancia solo se compara con una cota
    problema.solve(solver=cp.CLARABEL)
    return float(np.sqrt(max(problema.value, 0.0)))


def comprobar_criterio_gradiente(replicas=60, semilla=16):
    """Teorema del criterio del gradiente: identidad, descenso y cota."""
    rng = np.random.default_rng(semilla)
    redes = redes_prueba() + [
        ("completa sin lazos n=6", 6, completa_sin_lazos(6)),
        ("cadena de tres sin lazos", 3, CADENA),
        ("bipartita K22", 4, BIPARTITA)]
    for nombre, n, aristas in redes:
        dE = len(aristas)
        identificada = _identificada(n, aristas)
        e_id, e_des, e_der, mayores, c_op = 0.0, 0.0, 0.0, 0, 0.0
        r_beta, r_exp, brecha = np.inf, np.inf, np.inf
        for r in range(replicas if identificada else 15):
            S0 = covarianza_aleatoria(n, rng, gl=n + 2 * (r % 4))
            hueco, beta, explicita, Q = cota_gradiente(S0, n, aristas)
            G = gradiente_jacobiano(S0, n, aristas)
            s0 = coordenadas(S0)
            e_id = max(e_id, np.linalg.norm(matriz(Q @ s0, n) - G)
                       / np.linalg.norm(G))
            H = simetrica(n, rng) * np.linalg.eigvalsh(S0)[0]
            h = coordenadas(H)
            directo = (s0 + h) @ Q @ (s0 + h)
            e_des = max(e_des, abs(directo - (dE + 2 * np.sum(G * H)
                                              + h @ Q @ h)) / directo)
            mayores += hueco < -1e-9 * dE
            brecha = min(brecha, hueco)
            v = np.linalg.eigh(G)[1][:, 0]
            d = coordenadas(np.outer(v, v) - S0)
            derivada = ((s0 + d) @ Q @ (s0 + d) - (s0 - d) @ Q @ (s0 - d)) / 2
            e_der = max(e_der, abs(derivada + 2 * hueco) / (2 * hueco))
            c_op = max(c_op, np.linalg.norm(Q, 2)
                       * np.linalg.eigvalsh(S0)[0] ** 2 / dE)
            if identificada:
                dist = np.linalg.norm(limite_programa(S0, n, aristas) - S0)
            else:
                dist = distancia_a_minimizadores(S0, Q, n)
            r_beta = min(r_beta, dist / beta)
            r_exp = min(r_exp, beta / explicita)
        texto = (f"{nombre} (d_E={dE}, N(E)={{0}}: {identificada}): ‖Q0Σ0−∇φ_E(Σ0)‖"
                 f" rel. {e_id:.1e} | desarrollo de q0(Σ0+H) rel. {e_des:.1e} | "
                 f"g_min > d_E en {mayores} | mín (d_E−g_min) {brecha:.3e} | "
                 f"derivada hacia vvᵀ rel. {e_der:.1e} | mín dist/β0 "
                 f"{r_beta:.3f} | mín β0/cota explícita {r_exp:.3f} | máx "
                 f"‖Q0‖op λmin(Σ0)²/d_E {c_op:.3f}")
        s = punto_consistencia(n, aristas) if identificada else None
        if s is not None and s.min() > 1e-8:
            texto += (f" | en Σ°: d_E−g_min = "
                      f"{cota_gradiente(np.diag(s), n, aristas)[0]:.1e}")
        print(texto)
    # ejemplo en forma cerrada: triángulo sin lazos, riesgos no correlacionados
    aristas = completa_sin_lazos(3)
    s = np.array([1 / 2, 1 / 3, 1 / 6])
    S0 = np.diag(s)
    hueco, beta, explicita, _ = cota_gradiente(S0, 3, aristas)
    g = np.diag(gradiente_jacobiano(S0, 3, aristas))
    limite = limite_programa(S0, 3, aristas)
    print(f"ejemplo sin lazos n=3, Σ0 = diag(1/2,1/3,1/6): ∇φ_E(Σ0) = diag("
          f"{g[0]:.6f}, {g[1]:.6f}, {g[2]:.6f}) | d_E−g_min = {hueco:.6f} | "
          f"Σ* = diag({limite[0, 0]:.6f}, {limite[1, 1]:.6f}, "
          f"{limite[2, 2]:.6f}) | ‖Σ*−diag(16/25,9/25,0)‖ = "
          f"{np.linalg.norm(limite - np.diag([16 / 25, 9 / 25, 0])):.1e} | "
          f"‖Σ*−Σ0‖ = {np.linalg.norm(limite - S0):.4f} | β0 = {beta:.5f} | "
          f"cota explícita = {explicita:.5f}")
    peor, usados = 0.0, 0
    for _ in range(200):
        s = rng.dirichlet(np.full(3, 2.0))
        x = 1 - 2 * (1 - s) ** 2 / np.sum((1 - s) ** 2)
        if x.min() >= 0:
            usados += 1
            peor = max(peor, np.linalg.norm(
                limite_programa(np.diag(s), 3, aristas) - np.diag(x)))
    print(f"forma cerrada sin lazos n=3, Σ0 = diag(s): Σ* = diag(x) con x_k = "
          f"1 − 2(1−s_k)²/Σ_l(1−s_l)² en los {usados} de 200 sorteos con x ≥ 0, "
          f"error máx {peor:.1e}")


def _nucleo_red(n, aristas):
    """Base ortonormal de N(E), como matrices."""
    T = tensor_red(n, aristas)
    A = T.reshape(-1, T.shape[2])
    sv, vt = np.linalg.svd(A)[1:]
    return [matriz(k, n) for k in vt[int(np.sum(sv > 1e-10)):]]


def comprobar_emv(replicas=20, semilla=17):
    """Teorema de lo que estima la máxima verosimilitud (σ0 = 1).

    log Λ_0 = log det L_Σ − (d_E/2) log q_0 es log_lambda con Q_0 y m = 1.
    """
    rng = np.random.default_rng(semilla)
    print("-- (a) criterio poblacional: Λ_0(Σ) ≤ Λ_0(Σ0)")
    redes = redes_prueba() + [("cadena de tres sin lazos", 3, CADENA),
                              ("bipartita K22", 4, BIPARTITA)]
    for nombre, n, aristas in redes:
        dE = len(aristas)
        identificada = _identificada(n, aristas)
        peor, grad, cerrado, plano, recupera = -np.inf, 0.0, 0.0, 0.0, 0.0
        for r in range(replicas):
            S0 = covarianza_aleatoria(n, rng)
            Q = forma_limite(S0, n, aristas)
            f0 = log_lambda(S0, Q, 1, n, aristas)
            cerrado = max(cerrado, abs(
                f0 - (logdet_red(S0, n, aristas) - dE / 2 * np.log(dE))))
            for _ in range(200):
                S = covarianza_aleatoria(n, rng, gl=int(rng.integers(1, n + 3)))
                peor = max(peor, log_lambda(S, Q, 1, n, aristas) - f0)
            lmin = np.linalg.eigvalsh(S0)[0]
            for eps in (1e-1, 1e-2, 1e-3):
                S = S0 + eps * lmin * _traza_nula(n, rng)
                if identificada:
                    peor = max(peor, log_lambda(S, Q, 1, n, aristas) - f0)
            s0 = coordenadas(S0)
            G = gradiente_jacobiano(S0, n, aristas)
            grad = max(grad, np.linalg.norm(
                G - dE * matriz(Q @ s0, n) / (s0 @ Q @ s0)))
            for N in _nucleo_red(n, aristas):
                for eps in (0.2, 0.5):
                    c = 1 - eps * lmin * np.trace(N)
                    S = c * S0 + eps * lmin * N
                    plano = max(plano, abs(
                        log_lambda(S, Q, 1, n, aristas) - f0))
            if identificada and r < 5:
                inicios = [np.eye(n) / n, covarianza_aleatoria(n, rng),
                           covarianza_aleatoria(n, rng)]
                Sh = maximizar_lambda(Q, 1, n, aristas, inicios)[0]
                recupera = max(recupera, np.linalg.norm(Sh - S0))
        texto = (f"{nombre} (N(E)={{0}}: {identificada}): máx log Λ0(Σ) − "
                 f"log Λ0(Σ0) {peor:.3e} | ‖∇log Λ0(Σ0)‖ {grad:.1e} | error de "
                 f"log Λ0(Σ0) = φ_E(Σ0) − (d_E/2) log d_E: {cerrado:.1e}")
        if identificada:
            texto += f" | máx‖argmax Λ0 − Σ0‖ en 5 Σ0: {recupera:.1e}"
        else:
            texto += (f" | dim N(E) = {len(_nucleo_red(n, aristas))}, máx "
                      f"|log Λ0(cΣ0+N) − log Λ0(Σ0)| {plano:.1e}")
        print(texto)
    print("-- (b) estimador extendido frente a la solución del programa")
    for nombre, n, aristas in REDES_EMV:
        S0 = covarianza_aleatoria(n, np.random.default_rng(semilla + 1))
        limite = np.linalg.norm(limite_programa(S0, n, aristas) - S0)
        print(f"{nombre}: ‖Σ*−Σ0‖ = {limite:.4f}, λmin(Σ0) = "
              f"{np.linalg.eigvalsh(S0)[0]:.4f}")
        dE = len(aristas)
        for m in (50, 500, 5000, 50000):
            emv, sdp, escala, singulares = [], [], [], 0
            for _ in range(replicas):
                Q = forma_desde_momento(
                    muestra_momento(S0, n, aristas, m, rng), n, aristas)
                St = minimo_en_theta(Q, n)
                Sh = maximizar_lambda(Q, m, n, aristas, _inicios(St, n, rng))[0]
                emv.append(np.linalg.norm(Sh - S0))
                sdp.append(np.linalg.norm(St - S0))
                sh = coordenadas(Sh)
                escala.append(abs(sh @ Q @ sh / dE - 1))
                singulares += np.linalg.eigvalsh(Sh)[0] < 1e-8
            print(f"  m={m}: {replicas} muestras | ‖Σ̂−Σ0‖ media {np.mean(emv):.4f}"
                  f", máx {max(emv):.4f}, √m·media {np.sqrt(m) * np.mean(emv):.3f}"
                  f" | |σ̂²−1| media {np.mean(escala):.4f} | ‖Σ̃−Σ0‖ media "
                  f"{np.mean(sdp):.4f} | Σ̂ singulares {singulares}")


# ---- concavidad en Ω = Σ/σ y unicidad del estimador extendido
def criterio_omega(Omega, Q, n, aristas):
    """F_T(Ω)/(T−1) = log det L_Ω − <Ω, Q̂Ω>/2, salvo la constante; −inf fuera de D_E."""
    o = coordenadas(Omega)
    return logdet_red(Omega, n, aristas, umbral=0.0) - o @ Q @ o / 2


def gradiente_omega(Omega, Q, n, aristas):
    """∇F_T(Ω)/(T−1) = ∇φ_E(Ω) − Q̂Ω."""
    return (gradiente_jacobiano(Omega, n, aristas)
            - matriz(Q @ coordenadas(Omega), n))


def residuo_emv(Q, Sigma, n, aristas):
    """Lema de concavidad (b): Ψ = d_E Q̂Σ − q̂(Σ)∇φ_E(Σ) ⪰ 0, y entonces ΨΣ = 0.

    Devuelve max(−λmin Ψ, ‖ΨΣ‖)/‖d_E Q̂Σ‖ (0 en el estimador extendido) y Ψ.
    """
    s = coordenadas(Sigma)
    A = len(aristas) * matriz(Q @ s, n)
    Psi = A - (s @ Q @ s) * gradiente_jacobiano(Sigma, n, aristas)
    res = max(0.0, -np.linalg.eigvalsh(Psi)[0], np.linalg.norm(Psi @ Sigma))
    return res / np.linalg.norm(A), Psi


def _pulir_emv(Q, Sigma, n, aristas):
    """Refina Σ̂ con rango fijo: (∇φ_E(Ω) − Q̂Ω)Y = 0 con Ω = YYᵀ."""
    dE = len(aristas)
    s = coordenadas(Sigma)
    Omega = Sigma * np.sqrt(dE / (s @ Q @ s))     # Ω = Σ/σ̂, σ̂² = q̂(Σ)/d_E
    w, V = np.linalg.eigh(Omega)
    mejor, res_mejor = Sigma, residuo_emv(Q, Sigma, n, aristas)[0]
    rangos = {int(np.sum(w > t * w[-1])) for t in (1e-3, 1e-5, 1e-7)}
    for r in sorted(rangos):
        Y0 = V[:, -r:] * np.sqrt(np.clip(w[-r:], 0, None))

        def f(y):
            Y = y.reshape(n, r)
            Om = Y @ Y.T
            if np.linalg.eigvalsh(operador_red(Om, n, aristas))[0] <= 0:
                return np.full(n * r, 1e6)
            return (gradiente_omega(Om, Q, n, aristas) @ Y).ravel()

        sol = least_squares(f, Y0.ravel(), method="lm", xtol=1e-15,
                            ftol=1e-15, gtol=1e-15, max_nfev=400)
        Y = sol.x.reshape(n, r)
        M = Y @ Y.T
        M /= np.trace(M)
        if np.linalg.eigvalsh(operador_red(M, n, aristas))[0] <= 0:
            continue
        res = residuo_emv(Q, M, n, aristas)[0]
        if res < res_mejor:
            mejor, res_mejor = M, res
    return mejor, res_mejor


def emv_extendido(Q, n, aristas, inicios):
    """Estimador de máxima verosimilitud extendido y su residuo del Lema (b).

    Q es la matriz de S_T/(T−1). Parte del mejor punto de maximizar_lambda y lo
    refina; por la concavidad de F_T, un punto con residuo nulo es el máximo.
    """
    Sh = maximizar_lambda(Q, 1, n, aristas, inicios)[0]
    return _pulir_emv(Q, Sh, n, aristas)


def certificado_agente1(n, m=None):
    """Lema de concavidad (d), red completa sin lazos: D_j = B_{1,j+1}, j = 1..n−1.

    La muestra se completa con ceros hasta m = T−1 diferencias (m = n−1 si se
    omite). Calcula Ψ = d_E Q̂Σ̂ − q̂(Σ̂)∇φ_E(Σ̂) en Σ̂ = diag(0, 1/(n−1), …, 1/(n−1))
    con matrices de n×n y el operador de modelo.operador, sin el tensor de la
    red, de modo que sirve para n = 46. Devuelve λmin(L_Σ̂), la norma de
    Ψ − (n−1)(n−2)/(2m)·e_1e_1ᵀ y Ψ.
    """
    m = m or n - 1
    i, j = pares(n)
    dE = len(i)
    B = np.zeros((dE, n, n))
    B[np.arange(dE), i, j] = B[np.arange(dE), j, i] = 1 / RAIZ2
    Sh = np.diag([0.0] + [1 / (n - 1)] * (n - 1))
    w, V = np.linalg.eigh(operador(Sh))
    Ba = (V.T @ B.reshape(dE, n * n)).reshape(dE, n, n)
    G = 2 * np.einsum("a,aij,ajk->ik", 1 / w, Ba, Ba, optimize=True)
    A, S = np.zeros((n, n)), 0.0
    for k in range(1, n):
        D = np.zeros((n, n))
        D[0, k] = D[k, 0] = 1 / RAIZ2
        R = Sh @ D + D @ Sh
        np.fill_diagonal(R, 0.0)                 # R = L_Σ̂ D
        A += D @ R + R @ D                       # K_D^* K_D Σ̂
        S += np.sum(R * R)
    Psi = (dE * A - S * G) / m
    esperado = np.zeros((n, n))
    esperado[0, 0] = (n - 1) * (n - 2) / (2 * m)
    return w[0], np.linalg.norm(Psi - esperado), Psi


def momento_agente1(n, m=None):
    """Segundo momento muestral Ĉ de la muestra de certificado_agente1."""
    m = m or n - 1
    return np.diag([1.0 / m if a == 0 else 0.0
                    for a, _ in completa_sin_lazos(n)])


def comprobar_emv_unicidad(replicas=200, semilla=18):
    """Lema de concavidad en Ω = Σ/σ: identidad, concavidad, ejemplo y frecuencias.

    Cada bloque usa su propio generador (semilla, semilla+1, semilla+2).
    """
    rng = np.random.default_rng(semilla)
    print("-- (a) F_T(Σ/σ̂) = log Λ_T(Σ) + cte y concavidad en el punto medio")
    for nombre, n, aristas in REDES_EMV:
        dE = len(aristas)
        err, peor = 0.0, np.inf
        for _ in range(50):
            S0 = covarianza_aleatoria(n, rng)
            Q = forma_desde_momento(
                muestra_momento(S0, n, aristas, 2 * dE, rng), n, aristas)
            S = covarianza_aleatoria(n, rng)
            s = coordenadas(S)
            Om = S * np.sqrt(dE / (s @ Q @ s))
            err = max(err, abs(criterio_omega(Om, Q, n, aristas)
                               - log_lambda(S, Q, 1, n, aristas)
                               - dE / 2 * (np.log(dE) - 1)))
            O1 = covarianza_aleatoria(n, rng) * rng.uniform(0.5, 5)
            O2 = covarianza_aleatoria(n, rng) * rng.uniform(0.5, 5)
            medio = criterio_omega((O1 + O2) / 2, Q, n, aristas)
            peor = min(peor, medio - (criterio_omega(O1, Q, n, aristas)
                                      + criterio_omega(O2, Q, n, aristas)) / 2)
        print(f"{nombre}: error de la identidad {err:.1e} | mín de "
              f"F((Ω1+Ω2)/2) − (F(Ω1)+F(Ω2))/2 en 50 pares: {peor:.3e}")
    rng = np.random.default_rng(semilla + 1)
    print("-- (d) red completa sin lazos, muestra D_j = B_{1,j+1} (j = 1..n-1) y "
          "ceros hasta m: certificado en Σ̂ = diag(0, 1/(n-1), ..., 1/(n-1))")
    for n, m in ((3, 2), (3, 3), (4, 3), (5, 4), (10, 9), (46, 45), (46, 49)):
        lmin, err, Psi = certificado_agente1(n, m)
        texto = (f"n={n}, m={m}: λmin(L) = {lmin:.6f} | Ψ[1,1] = {Psi[0, 0]:.6f}"
                 f", (n-1)(n-2)/(2m) = {(n - 1) * (n - 2) / (2 * m):.6f}, "
                 f"‖Ψ − (n-1)(n-2)/(2m)·e1e1ᵀ‖ = {err:.1e}")
        if n <= 5:
            aristas = completa_sin_lazos(n)
            Q = forma_desde_momento(momento_agente1(n, m), n, aristas)
            Sd = np.diag([0.0] + [1 / (n - 1)] * (n - 1))
            Sh, res = emv_extendido(Q, n, aristas,
                                    _inicios(np.eye(n) / n, n, rng))
            texto += (f" | estimador calculado: ‖Σ̂ − diag‖ = "
                      f"{np.linalg.norm(Sh - Sd):.1e}, residuo {res:.1e}, "
                      f"residuo en diag {residuo_emv(Q, Sd, n, aristas)[0]:.1e}")
        print(texto)
    rng = np.random.default_rng(semilla + 2)
    print("-- frecuencia de estimador extendido singular (sin máximo en Θ)")
    casos = [("completa sin lazos n=3, Σ0 = diag(1/2,1/3,1/6)", 3,
              completa_sin_lazos(3), np.diag([1 / 2, 1 / 3, 1 / 6])),
             ("completa sin lazos n=3, Σ0 = I/3", 3, completa_sin_lazos(3),
              np.eye(3) / 3),
             ("completa sin lazos n=4, Σ0 = I/4", 4, completa_sin_lazos(4),
              np.eye(4) / 4),
             ("completa con lazos n=3, Σ0 = diag(1/2,1/3,1/6)", 3,
              completa_lazos(3), np.diag([1 / 2, 1 / 3, 1 / 6]))]
    for nombre, n, aristas, S0 in casos:
        partes = []
        for m in (3, 10, 50, 500):
            sing, dudosos, peor, holgura = 0, 0, 0.0, np.inf
            for _ in range(replicas):
                Q = forma_desde_momento(
                    muestra_momento(S0, n, aristas, m, rng), n, aristas)
                Sh, res = emv_extendido(
                    Q, n, aristas, _inicios(np.eye(n) / n, n, rng))
                lmin = np.linalg.eigvalsh(Sh)[0]
                if res > 1e-8 or 1e-12 < lmin < 1e-6:
                    dudosos += 1
                    continue
                peor = max(peor, res)
                if lmin <= 1e-12:
                    sing += 1
                    Psi = residuo_emv(Q, Sh, n, aristas)[1]
                    w, V = np.linalg.eigh(Sh)
                    nucleo = V[:, w <= 1e-12]
                    s = coordenadas(Sh)
                    holgura = min(holgura, np.linalg.eigvalsh(
                        nucleo.T @ Psi @ nucleo)[0] / (len(aristas) * (s @ Q @ s)))
            texto = f"m={m}: {sing} de {replicas}"
            if dudosos:
                texto += f" ({dudosos} sin clasificar)"
            texto += f", residuo máx {peor:.1e}"
            if sing:
                texto += f", holgura mín {holgura:.1e}"
            partes.append(texto)
        print(f"{nombre} | " + " | ".join(partes))


SECCIONES = [
    ("Tabla poblacional n = 46", tabla_poblacional),
    ("Teorema óptimo poblacional (a),(b): fórmula de q0 y programa",
     comprobar_formula_q0),
    ("Teorema amplificación, mayorización y rango", comprobar_espectro),
    ("Óptimo singular con n = 4 (control n = 5)", buscar_singular_n4),
    ("Límite definido positivo con n = 4: identidad de la demostración",
     comprobar_identidad_n4),
    ("Corolario dos regímenes (a) y corolario sin lazos: dos niveles",
     comprobar_dos_niveles),
    ("Corolario dos regímenes (b): espectro separado",
     comprobar_espectro_separado),
    ("Lema gradiente y concavidad del jacobiano", comprobar_jacobiano),
    ("Teorema único punto de consistencia", comprobar_punto_consistencia),
    ("Teorema el programa reduce el jacobiano", comprobar_jacobiano_menor),
    ("Corolario sin lazos con Σ0 diagonal", comprobar_sin_lazos_diagonal),
    ("Sin lazos con Σ0 no diagonal", comprobar_sin_lazos_no_diagonal),
    ("Sin lazos con Σ0 no diagonal: contraejemplo a la mayorización",
     contraejemplo_mayorizacion),
    ("Teorema asintótico (d): duplicación", comprobar_duplicacion),
    ("Teorema asintótico (a),(b),(c)", comprobar_asintotica),
    ("Teorema programa y máxima verosimilitud", comprobar_diferencia_emv),
    ("Observación: corrango y det L_Σ = 0", comprobar_corrango),
    ("Teorema criterio del gradiente del jacobiano",
     comprobar_criterio_gradiente),
    ("Teorema lo que estima la máxima verosimilitud", comprobar_emv),
    ("Lema concavidad en Ω y unicidad del estimador extendido",
     comprobar_emv_unicidad),
]


def main():
    inicio = time.time()
    print(f"python {platform.python_version()} | numpy {np.__version__} | scipy "
          f"{scipy.__version__} | cvxpy {cp.__version__} | mpmath "
          f"{mp.__version__} | Clarabel {TOL_SDP}")
    for titulo, funcion in SECCIONES:
        t = time.time()
        print(f"\n===== {titulo} [{funcion.__name__}] =====", flush=True)
        RESIDUOS_KKT.clear()
        funcion()
        if RESIDUOS_KKT:
            print(f"(programas resueltos: {len(RESIDUOS_KKT)}; peor residuo KKT "
                  f"relativo {max(RESIDUOS_KKT):.1e})")
        print(f"(tiempo de la sección: {time.time() - t:.0f} s)")
    print(f"\nTiempo total: {time.time() - inicio:.0f} s")


if __name__ == "__main__":
    main()
