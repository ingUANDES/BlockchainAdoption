"""Verificación simbólica (n = 2 y 3) del lema de verosimilitud del artículo A.

Texto verificado: ``paper/articuloA/secciones/lema_verosimilitud.tex``. Cada
objeto se calcula desde su definición y se compara con la fórmula cerrada. Cada
función ``comprobar_*`` devuelve datos y lanza ``AssertionError`` si una
identidad no se cumple. Ejecutar con

    python code/articuloA/lema_verosimilitud_sympy.py

Solo requiere sympy.
"""

from functools import lru_cache
from itertools import combinations

import sympy as sp

#: Casos (n, E). E es una tupla de pares (i, j), i <= j, con índices desde 0.
CASOS = {
    "n2_todos": (2, ((0, 0), (0, 1), (1, 1))),
    "n3_todos": (3, ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))),
    "n2_arista12": (2, ((0, 1),)),
    "n3_ocde": (3, ((0, 1), (0, 2), (1, 2))),
    "n3_cadena": (3, ((0, 1), (1, 2))),
}


# ---------------------------------------------------------------------------
# Definiciones
# ---------------------------------------------------------------------------

def simetrica(n, nombre="S"):
    """Matriz simétrica con símbolos nombre_ij, i <= j."""
    return sp.Matrix(n, n, lambda i, j: sp.Symbol(
        f"{nombre}{min(i, j) + 1}{max(i, j) + 1}", real=True))


def lambdas(n):
    """Valores propios simbólicos positivos."""
    return sp.symbols(f"l1:{n + 1}", positive=True)


def proyectar(X, E):
    """P_E: anula las entradas fuera de E."""
    n = X.rows
    return sp.Matrix(n, n, lambda i, j: X[i, j] if (min(i, j), max(i, j)) in E else 0)


def matriz_arista(n, E, x):
    """D en Sym_E con D_ij = x_e para e = {i,j}."""
    D = sp.zeros(n, n)
    for (i, j), v in zip(E, x):
        D[i, j] = D[j, i] = v
    return D


def operador(S, D, E):
    """L_Sigma(D) = P_E(Sigma D + D Sigma)."""
    return proyectar(S * D + D * S, E)


def J_E(S, E):
    """Matriz de L_Sigma en coordenadas de arista, derivando las entradas."""
    x = sp.symbols(f"x0:{len(E)}")
    Y = operador(S, matriz_arista(S.rows, E, x), E)
    return sp.Matrix([[sp.diff(Y[i, j], v) for v in x] for (i, j) in E])


def base_ortonormal(n, E):
    """Matrices B_e de la base ortonormal de Frobenius."""
    base = []
    for i, j in E:
        B = sp.zeros(n, n)
        if i == j:
            B[i, i] = 1
        else:
            B[i, j] = B[j, i] = 1 / sp.sqrt(2)
        base.append(B)
    return base


def K_E(S, E):
    """U_E^T (Sigma x I + I x Sigma) U_E, con vec apilando columnas."""
    n = S.rows
    U = sp.Matrix.hstack(*[B.vec() for B in base_ortonormal(n, E)])
    I = sp.eye(n)
    suma = sp.kronecker_product(S, I) + sp.kronecker_product(I, S)
    return (U.T * suma * U).applyfunc(sp.radsimp).applyfunc(sp.expand)


def frobenius(X, Y):
    """Producto de Frobenius tr(X^T Y)."""
    return sum(a * b for a, b in zip(X, Y))


def gradiente_frobenius(f, S):
    """Gradiente de Frobenius de f respecto de la matriz de símbolos S."""
    n = S.rows
    return sp.Matrix(n, n, lambda i, j: sp.diff(f, S[i, j]) * (1 if i == j else sp.Rational(1, 2)))


@lru_cache(maxsize=None)
def det_general(caso):
    """(Sigma, det J_E(Sigma)) con Sigma simétrica general."""
    n, E = CASOS[caso]
    S = simetrica(n)
    return S.as_immutable(), sp.expand(J_E(S, E).det(method="berkowitz"))


def _cero(expr, mensaje):
    """Aserción de que una expresión racional es idénticamente nula."""
    resto = sp.cancel(sp.together(expr))
    assert resto == 0, f"{mensaje}: resto = {sp.factor(resto)}"


def _cero_matriz(X, mensaje):
    for k, v in enumerate(X):
        _cero(v, f"{mensaje} [entrada {k}]")


# ---------------------------------------------------------------------------
# C1. Forma reducida
# ---------------------------------------------------------------------------

def _condiciones(S, M, E):
    """Residuos r_ij de las condiciones de primer orden, con W, P en E."""
    n = S.rows
    w = sp.symbols(f"w0:{len(E)}")
    fuera = [(i, j) for i, j in E if i < j]
    p = sp.symbols(f"p0:{len(fuera)}")
    W = matriz_arista(n, E, w)
    P = sp.zeros(n, n)
    for (i, j), v in zip(fuera, p):
        P[i, j], P[j, i] = v, -v
    SW = S * W
    r = {}
    for i, j in E:
        for a, b in {(i, j), (j, i)}:
            r[a, b] = M[a, b] - P[a, b] - 2 * SW[a, b]
    return r, W, P, list(w), list(p)


def comprobar_c1():
    """Identidades r_ij + r_ji y solución exacta del sistema completo."""
    informe = {"identidades": {}, "instancias": {}}
    for caso, (n, E) in CASOS.items():
        S = simetrica(n)
        M = sp.Matrix(n, n, sp.symbols(f"m0:{n * n}"))
        H = (M + M.T) / 2
        r, W, _, _, _ = _condiciones(S, M, E)
        R = H - (S * W + W * S)
        for i, j in E:
            if i == j:
                _cero(r[i, i] - R[i, i], f"C1 {caso} r_{i+1}{i+1}")
            else:
                _cero(r[i, j] + r[j, i] - 2 * R[i, j], f"C1 {caso} r_{i+1}{j+1}+r_{j+1}{i+1}")
        informe["identidades"][caso] = len(E)

    # Instancia racional: Sigma definida positiva, M sin simetría.
    Q = sp.Rational
    S = sp.Matrix([[Q(1, 2), Q(1, 10), Q(-1, 20)],
                   [Q(1, 10), Q(3, 10), Q(1, 15)],
                   [Q(-1, 20), Q(1, 15), Q(1, 5)]])
    assert all(S[:k, :k].det() > 0 for k in (1, 2, 3)), "Sigma no es definida positiva"
    M = sp.Matrix([[2, Q(-3, 7), 5], [Q(1, 3), -1, Q(4, 9)], [-2, Q(7, 5), Q(1, 11)]])
    H = (M + M.T) / 2
    for caso in ("n3_todos", "n3_ocde"):
        n, E = CASOS[caso]
        r, _, _, w, p = _condiciones(S, M, E)
        ecuaciones = list(r.values())
        soluciones = sp.linsolve(ecuaciones, w + p)
        assert len(soluciones) == 1, f"C1 {caso}: sin solución"
        sol = next(iter(soluciones))
        assert not any(v.free_symbols for v in sol), f"C1 {caso}: solución no única"
        A, _ = sp.linear_eq_to_matrix(ecuaciones, w + p)
        assert A.shape == (len(w + p),) * 2 and A.det() != 0, f"C1 {caso}: sistema singular"
        h = sp.Matrix([proyectar(H, E)[i, j] for i, j in E])
        esperado = J_E(S, E).LUsolve(h)
        _cero_matriz(sp.Matrix(sol[:len(w)]) - esperado, f"C1 {caso}: W != J^-1 h")
        informe["instancias"][caso] = list(esperado)
    return informe


# ---------------------------------------------------------------------------
# C2. Matriz del operador
# ---------------------------------------------------------------------------

def comprobar_c2():
    """K_E simétrica, semejante a J_E, mismo determinante y forma cuadrática.

    Incluye además la identidad <D, L D> = 2 tr(D Sigma D) del lema (a).
    """
    informe = {}
    for caso, (n, E) in CASOS.items():
        S = simetrica(n)
        J, K = J_E(S, E), K_E(S, E)
        T = sp.diag(*[1 if i == j else sp.sqrt(2) for i, j in E])
        _cero_matriz(K - K.T, f"C2 {caso}: K no es simétrica")
        _cero_matriz((K - T * J * T.inv()).applyfunc(sp.radsimp), f"C2 {caso}: K != T J T^-1")
        _cero(K.det(method="berkowitz") - det_general(caso)[1], f"C2 {caso}: det K != det J")
        # <D, L D> desde la definición, con D en coordenadas de arista.
        D = matriz_arista(n, E, sp.symbols(f"x0:{len(E)}"))
        _cero(frobenius(D, operador(S, D, E)) - 2 * (D * S * D).trace(), f"C2 {caso}: lema (a)")
        informe[caso] = len(E)
    return informe


# ---------------------------------------------------------------------------
# C3. Determinantes
# ---------------------------------------------------------------------------

def formulas_det(caso, S):
    """Fórmula cerrada de det J_E para Sigma general."""
    n = S.rows
    e1 = S.trace()
    e2 = sum(S.extract([i, j], [i, j]).det() for i, j in combinations(range(n), 2))
    if caso == "n2_todos":
        return 4 * S.det() * e1
    if caso == "n2_arista12":
        return e1
    e3 = S.det()
    return {
        "n3_todos": lambda: 8 * e3 * (e1 * e2 - e3),
        "n3_ocde": lambda: e1 * e2 - e3 + 4 * S[0, 1] * S[0, 2] * S[1, 2],
        "n3_cadena": lambda: (S[0, 0] + S[1, 1]) * (S[1, 1] + S[2, 2]) - S[0, 2] ** 2,
    }[caso]()


def comprobar_c3():
    """det J_E contra las fórmulas cerradas y constancia sobre tr Sigma = 1."""
    informe = {}
    for caso, (n, E) in CASOS.items():
        S, det = det_general(caso)
        _cero(det - formulas_det(caso, S), f"C3 {caso}")
        resto = 1 - sum(S[i, i] for i in range(n - 1))
        en_traza_1 = sp.factor(det.subs(S[n - 1, n - 1], resto))
        informe[caso] = {"constante": not en_traza_1.free_symbols,
                         "valor": en_traza_1 if not en_traza_1.free_symbols else None}
    for n in (2, 3):
        lam = lambdas(n)
        E = CASOS[f"n{n}_todos"][1]
        det = J_E(sp.diag(*lam), E).det()
        producto = sp.prod([lam[i] + lam[j] for i, j in E])
        _cero(det - producto, f"C3 diagonal n={n}")
        segunda = 2 ** n * sp.prod(lam) * sp.prod([a + b for a, b in combinations(lam, 2)])
        _cero(det - segunda, f"C3 lema (c), segunda igualdad, n={n}")
    return informe


# ---------------------------------------------------------------------------
# C4. Normalización
# ---------------------------------------------------------------------------

def _integral_directa(S, E, sigma):
    """Integral de exp(-||L D||^2/(2 sigma^2)) en coordenadas ortonormales z."""
    n = S.rows
    z = sp.symbols(f"z0:{len(E)}", real=True)
    D = sum((v * B for v, B in zip(z, base_ortonormal(n, E))), sp.zeros(n, n))
    Y = operador(S, D, E)
    exponente = sp.expand(-frobenius(Y, Y) / (2 * sigma ** 2))
    integrando = sp.exp(exponente)
    for v in z:
        integrando = sp.integrate(integrando, (v, -sp.oo, sp.oo))
    return sp.powsimp(integrando, force=True)


def comprobar_c4():
    """Integral gaussiana directa y equivalente algebraico para Sigma general."""
    sigma = sp.Symbol("sigma", positive=True)
    l1, l2 = lambdas(2)
    informe = {}
    directos = {
        # Con E = {12}, L D depende de Sigma solo por su traza.
        "n2_arista12": sp.diag(l1, l2),
        "n2_todos": sp.diag(l1, l2),
    }
    for caso, S in directos.items():
        E = CASOS[caso][1]
        integral = _integral_directa(S, E, sigma)
        esperado = (2 * sp.pi * sigma ** 2) ** sp.Rational(len(E), 2) / J_E(S, E).det()
        # Ambos lados son positivos: se comparan los cuadrados, porque sympy
        # deja sqrt(l1^2 + 2 l1 l2 + l2^2) sin reducir a l1 + l2.
        assert integral.is_positive is not False and esperado.is_positive is not False
        _cero(integral ** 2 - esperado ** 2, f"C4 {caso}: integral^2 - fórmula^2")
        informe[caso] = integral

    # Sigma general: ||L D||^2 = z' K^2 z y det(sigma^2 K^-2) = sigma^(2d)/det(J)^2.
    for caso, (n, E) in CASOS.items():
        S = simetrica(n)
        K = K_E(S, E)
        z = sp.Matrix(sp.symbols(f"z0:{len(E)}", real=True))
        D = sum((v * B for v, B in zip(z, base_ortonormal(n, E))), sp.zeros(n, n))
        Y = operador(S, D, E)
        _cero(sp.radsimp(sp.expand(frobenius(Y, Y) - (z.T * K * K * z)[0])),
              f"C4 {caso}: forma cuadrática")
        d = len(E)
        # det(K^-2) = det(K)^-2 por multiplicatividad; se comprueba det(K^2).
        _cero((K * K).det(method="berkowitz") - det_general(caso)[1] ** 2,
              f"C4 {caso}: det de la covarianza, d={d}")
    return informe


# ---------------------------------------------------------------------------
# C5. Gradiente del jacobiano (todos los pares)
# ---------------------------------------------------------------------------

def gradiente_phi_diagonal(n):
    """(lambda, gradiente de Frobenius de log det J_E evaluado en diag(lambda))."""
    S, det = det_general(f"n{n}_todos")
    lam = lambdas(n)
    punto = {S[i, j]: (lam[i] if i == j else 0) for i in range(n) for j in range(i, n)}
    G = gradiente_frobenius(det, S).subs(punto, simultaneous=True) / det.subs(punto, simultaneous=True)
    return lam, G.applyfunc(sp.cancel)


def _coeficientes_positivos(expr, gens):
    num, den = sp.fraction(sp.cancel(sp.together(expr)))
    pn, pd = sp.Poly(num, *gens), sp.Poly(den, *gens)
    if all(c < 0 for c in pd.coeffs()):
        pn, pd = -pn, -pd
    return all(c > 0 for c in pn.coeffs()) and all(c > 0 for c in pd.coeffs())


def comprobar_c5():
    """g_k, Euler, punto I/n, monotonía y caso n = 2 general.

    Como control adicional de la proposición (c), evalúa la descomposición
    espectral en una Sigma no diagonal Q diag(l) Q' con Q ortogonal racional.
    """
    informe = {}
    for n in (2, 3):
        lam, G = gradiente_phi_diagonal(n)
        g = [G[k, k] for k in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    _cero(G[i, j], f"C5 n={n}: componente fuera de la diagonal")
        for k in range(n):
            formula = 1 / (2 * lam[k]) + sum(1 / (lam[k] + lam[j]) for j in range(n))
            _cero(g[k] - formula, f"C5 n={n}: g_{k+1}")
        d = sp.Rational(n * (n + 1), 2)
        _cero(sum(a * b for a, b in zip(lam, g)) - d, f"C5 n={n}: Euler")
        uniforme = {l: sp.Rational(1, n) for l in lam}
        assert all(v.subs(uniforme) == d for v in g), f"C5 n={n}: g_k(I/n) != d_E"
        for i, k in combinations(range(n), 2):
            for a, b in ((i, k), (k, i)):
                cociente = (g[a] - g[b]) / (lam[b] - lam[a])
                assert _coeficientes_positivos(cociente, lam), f"C5 n={n}: monotonía {a+1},{b+1}"
        informe[f"g_n{n}"] = g

        S, det = det_general(f"n{n}_todos")
        Q = sp.Matrix([[3, -4], [4, 3]]) / 5 if n == 2 else \
            sp.Matrix([[2, -2, 1], [1, 2, 2], [2, 1, -2]]) / 3
        assert Q.T * Q == sp.eye(n)
        valores = [sp.Rational(1, k) for k in (2, 3, 6)][:n]
        punto_S = Q * sp.diag(*valores) * Q.T
        punto = {S[i, j]: punto_S[i, j] for i in range(n) for j in range(i, n)}
        directo = gradiente_frobenius(det, S).subs(punto) / det.subs(punto)
        en_valores = dict(zip(lam, valores))
        espectral = Q * sp.diag(*[v.subs(en_valores) for v in g]) * Q.T
        _cero_matriz(directo - espectral, f"C5 n={n}: forma espectral con Q racional")

    S, det = det_general("n2_todos")
    S = sp.Matrix(S)
    _cero_matriz(gradiente_frobenius(det, S) / det - (S.inv() + sp.eye(2) / S.trace()),
                 "C5 n=2 general")
    return informe


# ---------------------------------------------------------------------------
# C6. Gradiente del objetivo (todos los pares)
# ---------------------------------------------------------------------------

def comprobar_c6():
    """Gradiente de s(Sigma) = ||Sigma D + D Sigma||^2, Euler y valor en I/n."""
    for n in (2, 3):
        S, D = simetrica(n), simetrica(n, "D")
        Y = S * D + D * S
        s = sp.expand(frobenius(Y, Y))
        G = gradiente_frobenius(s, S)
        _cero_matriz(G - 2 * (D * D * S + 2 * D * S * D + S * D * D), f"C6 n={n}: gradiente")
        _cero(frobenius(G, S) - 2 * s, f"C6 n={n}: Euler")
        en_uniforme = {S[i, j]: (sp.Rational(1, n) if i == j else 0)
                       for i in range(n) for j in range(i, n)}
        _cero_matriz(G.subs(en_uniforme, simultaneous=True) - sp.Rational(8, n) * D * D,
                     f"C6 n={n}: en I/n")
    return {"n": (2, 3)}


# ---------------------------------------------------------------------------
# C7. Objetivo poblacional
# ---------------------------------------------------------------------------

def q_normalizado(S, K0_inv, E):
    """q(Sigma)/sigma0^2 = ||K_E(Sigma) K_E(Sigma0)^-1||_F^2."""
    A = K_E(S, E) * K0_inv
    return sum(sp.radsimp(sp.expand(a)) ** 2 for a in A)


def comprobar_c7_diagonal():
    """(i) q en el caso diagonal."""
    for n in (2, 3):
        E = CASOS[f"n{n}_todos"][1]
        lam = lambdas(n)
        s = sp.symbols(f"s1:{n + 1}")
        q = q_normalizado(sp.diag(*s), K_E(sp.diag(*lam), E).inv(method="LU"), E)
        _cero(q - sum((s[i] + s[j]) ** 2 / (lam[i] + lam[j]) ** 2 for i, j in E), f"C7(i) n={n}")
    return {"n": (2, 3)}


def gradientes_en_sigma0():
    """Lista de (nombre, grad q(Sigma0)/sigma0^2, grad phi_E(Sigma0)).

    Cubre Sigma0 diagonal (n = 2, 3, todos los pares) y Sigma0 simétrica
    general (n = 2 todos los pares, OCDE y cadena).
    """
    salida = []
    for n in (2, 3):
        caso = f"n{n}_todos"
        E = CASOS[caso][1]
        lam = lambdas(n)
        S = simetrica(n)
        q = q_normalizado(S, K_E(sp.diag(*lam), E).inv(method="LU"), E)
        punto = {S[i, j]: (lam[i] if i == j else 0) for i in range(n) for j in range(i, n)}
        grad_q = gradiente_frobenius(q, S).subs(punto, simultaneous=True)
        salida.append((f"{caso}, Sigma0 diagonal", grad_q, gradiente_phi_diagonal(n)[1]))
    for caso in ("n2_todos", "n3_ocde", "n3_cadena"):
        n, E = CASOS[caso]
        S, S0 = simetrica(n), simetrica(n, "R")
        al_0 = {S[i, j]: S0[i, j] for i in range(n) for j in range(i, n)}
        K0 = K_E(S0, E)
        det0 = sp.expand(K0.det(method="berkowitz"))
        # K0^-1 = adj/det: q * det^2 es polinomial.
        q_det2 = q_normalizado(S, K0.adjugate().applyfunc(sp.expand), E)
        grad_q = gradiente_frobenius(q_det2, S).subs(al_0, simultaneous=True).applyfunc(sp.expand)
        _, det = det_general(caso)
        grad_phi = gradiente_frobenius(det, S).subs(al_0, simultaneous=True) / det.subs(al_0, simultaneous=True)
        salida.append((f"{caso}, Sigma0 general", grad_q / det0 ** 2, grad_phi))
    return salida


def comprobar_c7_gradientes():
    """(ii) y (v): grad q(Sigma0) = 2 sigma0^2 grad phi_E(Sigma0), puntaje nulo."""
    sigma0 = sp.Symbol("sigma0", positive=True)
    nombres = []
    for nombre, grad_q_norm, grad_phi in gradientes_en_sigma0():
        grad_q = sigma0 ** 2 * grad_q_norm
        _cero_matriz(grad_q - 2 * sigma0 ** 2 * grad_phi, f"C7(ii) {nombre}")
        _cero_matriz(grad_phi - grad_q / (2 * sigma0 ** 2), f"C7(v) {nombre}: puntaje esperado")
        nombres.append(nombre)
    return {"casos": nombres}


def comprobar_c7_n2():
    """(iii) n = 2: forma de q y minimizador sobre a + c = 1."""
    E = CASOS["n2_todos"][1]
    l1, l2 = lambdas(2)
    a, b, c = sp.symbols("a b c", real=True)
    q = q_normalizado(sp.Matrix([[a, b], [b, c]]), K_E(sp.diag(l1, l2), E).inv(method="LU"), E)
    formula = (a ** 2 / l1 ** 2 + c ** 2 / l2 ** 2 + (a + c) ** 2 / (l1 + l2) ** 2
               + b ** 2 * (1 / (2 * l1 ** 2) + 1 / (2 * l2 ** 2) + 4 / (l1 + l2) ** 2))
    _cero(q - formula, "C7(iii): forma de q")

    # Restricción a + c = 1 con l1 = l, l2 = 1 - l.
    l = sp.Symbol("l", positive=True)
    qr = q.subs({l1: l, l2: 1 - l}, simultaneous=True).subs(c, 1 - a)
    a_est = l ** 2 / (l ** 2 + (1 - l) ** 2)
    for v in (a, b):
        _cero(sp.diff(qr, v).subs({a: a_est, b: 0}), f"C7(iii): primer orden en {v}")
    _cero(1 - a_est - (1 - l) ** 2 / (l ** 2 + (1 - l) ** 2), "C7(iii): c*")
    # Hessiana restringida, con l1, l2 libres y positivos (l1 + l2 = 1).
    Hs = sp.hessian(q.subs(c, 1 - a), (a, b)).applyfunc(sp.together)
    _cero(Hs[0, 1], "C7(iii): término cruzado")
    assert all(_coeficientes_positivos(Hs[k, k], (l1, l2)) for k in (0, 1)), "C7(iii): hessiana"
    ejemplo = (a_est.subs(l, sp.Rational(4, 5)), 1 - a_est.subs(l, sp.Rational(4, 5)))
    assert ejemplo == (sp.Rational(16, 17), sp.Rational(1, 17)), f"C7(iii): ejemplo {ejemplo}"
    return {"ejemplo": ejemplo}


def comprobar_c7_n3():
    """(iv) KKT exactas para Sigma0 = diag(1/2, 1/3, 1/6)."""
    n, E = CASOS["n3_todos"]
    lam = (sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 6))
    K0_inv = K_E(sp.diag(*lam), E).inv(method="LU")
    s = sp.symbols("s1:4", real=True)
    nu = sp.Symbol("nu", real=True)
    q = q_normalizado(sp.diag(*s), K0_inv, E)
    kkt = [sp.diff(q, v) - nu for v in s] + [sum(s) - 1]
    soluciones = sp.linsolve(kkt, list(s) + [nu])
    assert len(soluciones) == 1
    sol = next(iter(soluciones))
    assert not any(v.free_symbols for v in sol), "C7(iv): KKT sin solución única"
    s_est, nu_est = sol[:3], sol[3]
    assert all(v > 0 for v in s_est), "C7(iv): s* no es positivo"
    assert tuple(s_est) != lam, "C7(iv): s* = lambda"

    S = simetrica(n)
    q_full = q_normalizado(S, K0_inv, E)
    G = gradiente_frobenius(q_full, S)
    diagonal = {S[i, j]: (s[i] if i == j else 0) for i in range(n) for j in range(i, n)}
    G_diag = G.subs(diagonal, simultaneous=True)
    for i, j in combinations(range(n), 2):
        _cero(G_diag[i, j], "C7(iv): gradiente fuera de la diagonal")
    variables = [S[i, j] for i, j in E]
    Hs = sp.hessian(q_full, variables)
    menores = [Hs[:k, :k].det() for k in range(1, len(variables) + 1)]
    assert all(m > 0 for m in menores), f"C7(iv): hessiana no definida positiva {menores}"
    return {
        "s": tuple(s_est),
        "nu": nu_est,
        "lambda": lam,
        "razon_s": max(s_est) / min(s_est),
        "razon_lambda": max(lam) / min(lam),
        "menores": menores,
    }


COMPROBACIONES = (
    ("C1 forma reducida", comprobar_c1),
    ("C2 matriz del operador", comprobar_c2),
    ("C3 determinantes", comprobar_c3),
    ("C4 normalización", comprobar_c4),
    ("C5 gradiente del jacobiano", comprobar_c5),
    ("C6 gradiente del objetivo", comprobar_c6),
    ("C7(i) q diagonal", comprobar_c7_diagonal),
    ("C7(ii,v) gradientes y puntaje", comprobar_c7_gradientes),
    ("C7(iii) minimizador n=2", comprobar_c7_n2),
    ("C7(iv) minimizador n=3", comprobar_c7_n3),
)


def main():
    """Corre todas las comprobaciones e imprime el informe."""
    print(f"sympy {sp.__version__}")
    fallas = 0
    for nombre, funcion in COMPROBACIONES:
        try:
            datos = funcion()
        except AssertionError as error:
            fallas += 1
            print(f"[NO coincide] {nombre}: {error}")
            continue
        print(f"[coincide] {nombre}")
        if funcion is comprobar_c1:
            print(f"    casos: {', '.join(datos['identidades'])}; "
                  f"instancias resueltas: {', '.join(datos['instancias'])}")
        elif funcion is comprobar_c3:
            for caso, d in datos.items():
                estado = f"constante = {d['valor']}" if d["constante"] else "no constante"
                print(f"    {caso}: det J sobre tr Sigma = 1 {estado}")
        elif funcion is comprobar_c7_gradientes:
            print(f"    casos: {'; '.join(datos['casos'])}")
        elif funcion is comprobar_c7_n2:
            print(f"    lambda = (4/5, 1/5): (a, c) = {datos['ejemplo']}")
        elif funcion is comprobar_c7_n3:
            print(f"    lambda = {datos['lambda']}")
            print(f"    s* = {datos['s']}, nu = {datos['nu']}")
            print(f"    max/min: s* = {datos['razon_s']}, lambda = {datos['razon_lambda']}")
    print(f"{len(COMPROBACIONES) - fallas} de {len(COMPROBACIONES)} comprobaciones coinciden")
    if fallas:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
