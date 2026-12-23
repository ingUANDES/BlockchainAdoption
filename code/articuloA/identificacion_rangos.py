"""Verificación numérica de la identificación de Sigma con aristas prohibidas.

Para un grafo de aristas permitidas E, calcula el rango de la aplicación
S -> L_S, con L_S(D) = P_E(S D + D S) y D en Sym_E, y lo compara con el valor
del teorema n(n+1)/2 - b(G) - p2(G), donde b(G) es el número de componentes
bipartitas sin lazos y p2(G) el número de pares de agentes distintos sin
contraparte común. Calcula además el número de diferencias gaussianas con que
se alcanza ese rango; el número mínimo de diferencias de la red completa (con y
sin lazos), la estrella y K_{2,q}, con rangos exactos sobre los racionales para
los testigos explícitos; y el condicionamiento de la matriz de información en la
red de la OCDE, por número de diferencias y por coordenadas. Comprueba además con
sympy las identidades algebraicas de los testigos de la red completa sin lazos, y
mide la estabilidad numérica de los valores singulares de la red de la OCDE.

Sustenta el Lema «Dos matrices con núcleo trivial en la red completa sin
lazos», las Proposiciones «Número mínimo de diferencias» y «Número mínimo de
diferencias en K_{2,q}», la Tabla «Déficit en familias de grafos» y la
Observación «Rango completo y condicionamiento del objetivo en la red de la
OCDE» de paper/articuloA/secciones/identificacion.tex (issue #14 de
ingUANDES/BlockchainAdoption).

Ejecución desde la raíz del repositorio:

    python code/articuloA/identificacion_rangos.py [--material RUTA]
        [--salida CARPETA]

El material suplementario de Jalan, Chakrabarti y Sarkar (2024, Operations
Research, https://doi.org/10.1287/opre.2022.0678) no se versiona: RUTA es la
carpeta `code` de ese material. Si se omite, se usa la variable de entorno
JCS_CODE.

Con --salida se escriben en CARPETA el operador, los valores singulares, la
dirección débil y los diagnósticos de estabilidad de la red de la OCDE. Esa
carpeta contiene datos derivados del material de los autores y no debe
versionarse.

La comprobación simbólica requiere sympy; el resto, solo numpy.
"""

import argparse
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np

import material

SHA256_DIFERENCIAS_OCDE = (
    "7048cd61d4c04330ba3fc204c0945f0b5b7b80630ab6c813542f51041ab9dac3")


# --- Grafo -----------------------------------------------------------------

def pares_libres(n):
    """Pares (p, q), p <= q, en orden lexicográfico."""
    return [(p, q) for p in range(n) for q in range(p, n)]


def normaliza_aristas(n, aristas):
    """Lista ordenada y sin repetidos de aristas (i, j) con i <= j."""
    salida = set()
    for i, j in aristas:
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"arista ({i}, {j}) fuera de rango para n={n}")
        salida.add((min(i, j), max(i, j)))
    return sorted(salida)


def contrapartes(n, aristas):
    """Conjuntos J_i; J_i contiene a i si y solo si hay lazo en i."""
    J = [set() for _ in range(n)]
    for i, j in normaliza_aristas(n, aristas):
        J[i].add(j)
        J[j].add(i)
    return J


def _componentes(n, aristas):
    """Componentes conexas como (colores, bipartita_sin_lazos)."""
    J = contrapartes(n, aristas)
    color = {}
    for raiz in range(n):
        if raiz in color:
            continue
        color[raiz] = 1
        componente = {raiz: 1}
        pendientes = [raiz]
        bipartita = True
        while pendientes:
            u = pendientes.pop()
            for v in J[u]:
                if v not in color:
                    color[v] = componente[v] = -color[u]
                    pendientes.append(v)
                elif color[v] == color[u]:
                    # Lazo (v == u) o ciclo de longitud impar.
                    bipartita = False
        yield componente, bipartita


def componentes_bipartitas(n, aristas):
    """b(G): componentes conexas bipartitas y sin lazos."""
    return sum(bipartita for _, bipartita in _componentes(n, aristas))


def pares_sin_contraparte_comun(n, aristas):
    """Pares (i, k), i < k, con J_i y J_k disjuntos."""
    J = contrapartes(n, aristas)
    return [(i, k) for i in range(n) for k in range(i + 1, n)
            if J[i].isdisjoint(J[k])]


def deficit_teorico(n, aristas):
    """(b, p2)."""
    return (componentes_bipartitas(n, aristas),
            len(pares_sin_contraparte_comun(n, aristas)))


def rango_teorico(n, aristas):
    """n(n+1)/2 - b - p2."""
    b, p2 = deficit_teorico(n, aristas)
    return n * (n + 1) // 2 - b - p2


def base_nucleo(n, aristas):
    """Base de N(E) según el teorema."""
    base = []
    for i, k in pares_sin_contraparte_comun(n, aristas):
        S = np.zeros((n, n))
        S[i, k] = S[k, i] = 1.0
        base.append(S)
    for componente, bipartita in _componentes(n, aristas):
        if bipartita:
            S = np.zeros((n, n))
            for v, signo in componente.items():
                S[v, v] = signo
            base.append(S)
    return base


# --- Operador y matriz de información --------------------------------------

def _mascara(n, aristas):
    mascara = np.zeros((n, n), dtype=bool)
    for i, j in normaliza_aristas(n, aristas):
        mascara[i, j] = mascara[j, i] = True
    return mascara


def aplica_L(S, D, aristas):
    """P_E(S D + D S)."""
    return np.where(_mascara(len(S), aristas), S @ D + D @ S, 0.0)


def matriz_informacion(n, aristas, diferencias):
    """Matriz de S -> (L_S D_t)_t.

    Columnas: pares_libres(n). Filas: para cada D_t, las aristas en orden
    lexicográfico. Tamaño (m |E|) x n(n+1)/2.
    """
    E = normaliza_aristas(n, aristas)
    ncol = n * (n + 1) // 2
    indice = np.zeros((n, n), dtype=int)
    for c, (p, q) in enumerate(pares_libres(n)):
        indice[p, q] = indice[q, p] = c
    I = np.array([i for i, _ in E], dtype=int)
    J = np.array([j for _, j in E], dtype=int)
    filas = np.arange(len(E))[:, None]
    bloques = [np.zeros((0, ncol))]
    for D in diferencias:
        M = np.zeros((len(E), ncol))
        # (S D)[i,j]: el coeficiente de S[i,a] es D[a,j].
        np.add.at(M, (filas, indice[I, :]), D[:, J].T)
        # (D S)[i,j]: el coeficiente de S[a,j] es D[i,a].
        np.add.at(M, (filas, indice[:, J].T), D[I, :])
        bloques.append(M)
    return np.vstack(bloques)


def rango(matriz, tol_rel=1e-9):
    """Número de valores singulares mayores que tol_rel veces el mayor."""
    if matriz.size == 0:
        return 0
    s = np.linalg.svd(matriz, compute_uv=False)
    if s[0] == 0:
        return 0
    return int(np.sum(s > tol_rel * s[0]))


def rango_racional(matriz):
    """Rango exacto sobre los racionales de una matriz de entradas enteras."""
    A = np.asarray(matriz)
    if not (np.all(np.isfinite(A)) and np.all(A == np.round(A))):
        raise ValueError("rango_racional requiere entradas enteras")
    filas = [[Fraction(int(x)) for x in fila] for fila in A.tolist()]
    r = 0
    for c in range(A.shape[1]):
        pivote = next((i for i in range(r, len(filas)) if filas[i][c]), None)
        if pivote is None:
            continue
        filas[r], filas[pivote] = filas[pivote], filas[r]
        no_nulas = [k for k in range(c, A.shape[1]) if filas[r][k]]
        for i in range(r + 1, len(filas)):
            if filas[i][c]:
                factor = filas[i][c] / filas[r][c]
                for k in no_nulas:
                    filas[i][k] -= factor * filas[r][k]
        r += 1
    return r


def _factor_r(n, aristas, diferencias):
    """Factor triangular con los valores singulares de la matriz de información.

    Acumula QR por bloques y descarta las filas nulas, sin formar la matriz
    completa.
    """
    ncol = n * (n + 1) // 2
    R = np.zeros((0, ncol))
    pendientes, nfilas = [], 0
    for D in diferencias:
        M = matriz_informacion(n, aristas, [D])
        M = M[np.any(M != 0, axis=1)]
        pendientes.append(M)
        nfilas += len(M)
        if nfilas >= ncol:
            R = np.linalg.qr(np.vstack([R, *pendientes]), mode="r")
            pendientes, nfilas = [], 0
    if pendientes:
        R = np.linalg.qr(np.vstack([R, *pendientes]), mode="r")
    return R


# --- Diferencias ------------------------------------------------------------

def diferencias_canonicas(n, aristas):
    """Base canónica de Sym_E: una matriz por arista."""
    salida = []
    for i, j in normaliza_aristas(n, aristas):
        D = np.zeros((n, n))
        D[i, j] = D[j, i] = 1.0
        salida.append(D)
    return salida


def diferencias_gaussianas(n, aristas, m, semilla=0):
    """m matrices simétricas con soporte en E y entradas N(0,1)."""
    E = normaliza_aristas(n, aristas)
    generador = np.random.default_rng(semilla)
    salida = []
    for _ in range(m):
        D = np.zeros((n, n))
        for (i, j), z in zip(E, generador.standard_normal(len(E))):
            D[i, j] = D[j, i] = z
        salida.append(D)
    return salida


def rango_exacto(n, aristas):
    """Rango de S -> L_S, evaluado en la base canónica de Sym_E."""
    return rango(_factor_r(n, aristas, diferencias_canonicas(n, aristas)))


def rango_muestral(n, aristas, m, semilla=0):
    """Rango de la matriz de información con m diferencias gaussianas."""
    return rango(matriz_informacion(
        n, aristas, diferencias_gaussianas(n, aristas, m, semilla)))


def diferencias_hasta_rango_maximo(n, aristas, semilla=0, maximo=None):
    """Menor m >= 1 con rango muestral igual al teórico; None si no se alcanza."""
    if maximo is None:
        maximo = len(normaliza_aristas(n, aristas))
    objetivo = rango_teorico(n, aristas)
    for m in range(1, maximo + 1):
        if rango_muestral(n, aristas, m, semilla) == objetivo:
            return m
    return None


# --- Número mínimo de diferencias -------------------------------------------

def _simetrica(n, pares):
    """Matriz n x n con unos en los pares (numerados desde 1) y sus simétricos."""
    D = np.zeros((n, n))
    for i, j in pares:
        D[i - 1, j - 1] = D[j - 1, i - 1] = 1.0
    return D


def par_red_completa_sin_lazos(n):
    """Testigos [D1, D2] del rango n(n+1)/2 en la red completa sin lazos."""
    if n < 4:
        raise ValueError(f"se requiere n >= 4 y se recibió n={n}")
    if n == 4:
        return [_simetrica(n, [(1, 2), (2, 3)]),
                _simetrica(n, [(1, 4), (2, 4), (2, 3)])]
    return [np.ones((n, n)) - np.eye(n), _simetrica(n, [(1, 2), (2, 3)])]


def minimo_diferencias_teorico(familia, parametro):
    """Menor número m* de diferencias con que se alcanza el rango máximo.

    familia: "completa_con_lazos" o "completa_sin_lazos" (parametro = n),
    "estrella" o "programa" (parametro = q).
    """
    if familia == "completa_con_lazos" and parametro >= 1:
        return 1
    if familia == "completa_sin_lazos" and parametro >= 3:
        return 3 if parametro == 3 else 2
    if familia == "estrella" and parametro >= 1:
        return parametro
    if familia == "programa" and parametro >= 1:
        return max(2, (parametro + 1) // 2)
    raise ValueError(f"caso no cubierto: {familia!r} con parámetro {parametro}")


def diferencias_explicitas_programa(q):
    """m = max(2, ceil(q/2)) diferencias enteras para K_{2,q} (red_programa).

    La diferencia t tiene D[0, i] = u_t[i] y D[q+1, i] = v_t[i], i = 1..q, con
    e_j el vector canónico j de R^q y e_j = 0 si j > q.
    """
    if q < 1:
        raise ValueError(f"se requiere q >= 1 y se recibió q={q}")
    m = max(2, (q + 1) // 2)
    # Índices j de los e_j que suman cada u_t y cada v_t.
    soportes = [((1,), (3,)), ((4,), (1, 2))]
    soportes += [((2 * t - 1,), (2 * t,)) for t in range(3, m + 1)]
    salida = []
    for u, v in soportes:
        D = np.zeros((q + 2, q + 2), dtype=int)
        for fila, indices in ((0, u), (q + 1, v)):
            for j in indices:
                if j <= q:
                    D[fila, j] = D[j, fila] = 1
        salida.append(D)
    return salida


# --- Comprobación simbólica -------------------------------------------------

def comprobacion_simbolica(n):
    """Identidades de los testigos de la red completa sin lazos, n >= 4.

    Los agentes se numeran desde 1. Todas las igualdades son exactas.
    """
    import sympy

    if n < 4:
        raise ValueError(f"se requiere n >= 4 y se recibió n={n}")
    s = {(i, j): sympy.Symbol(f"s_{i}_{j}")
         for i in range(1, n + 1) for j in range(i, n + 1)}
    incognitas = list(s.values())

    def S_(i, j):
        return s[min(i, j), max(i, j)]

    S = sympy.Matrix(n, n, lambda a, b: S_(a + 1, b + 1))

    def entera(D):
        return sympy.Matrix(np.asarray(D).astype(int).tolist())

    def L(M, D):
        producto = M * D + D * M
        return sympy.Matrix(n, n, lambda a, b: 0 if a == b else producto[a, b])

    def iguales(a, b):
        return sympy.expand(a - b) == 0

    def soluciones(matrices):
        """Solución general de {L_S D = 0 para D en matrices}."""
        ecuaciones = [L(S, D)[a, b] for D in matrices
                      for a in range(n) for b in range(a + 1, n)]
        conjunto = sympy.linsolve(ecuaciones, incognitas)
        return next(iter(conjunto))

    def dimension(solucion):
        return len(set().union(*(x.free_symbols for x in solucion)))

    D1, D2 = (entera(D) for D in par_red_completa_sin_lazos(n))
    L1, L2 = L(S, D1), L(S, D2)
    pares = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)]
    resultado = {}

    if n >= 5:
        sumas = [sum(S.row(a)) for a in range(n)]
        resultado["identidad_D1"] = all(
            iguales(L1[i - 1, j - 1],
                    sumas[i - 1] + sumas[j - 1] - 2 * S_(i, j))
            for i, j in pares)

        r = sympy.symbols(f"r_1:{n + 1}")
        R = sum(r)
        T = sympy.Matrix(n, n, lambda a, b: (
            sympy.Rational(4 - n, 2) * r[a] - R / 2 if a == b
            else (r[a] + r[b]) / 2))
        LT = L(T, D1)
        resultado["parametrizacion_D1"] = (
            all(iguales(x, 0) for x in LT)
            and all(iguales(sum(T.row(a)), r[a]) for a in range(n)))
        resultado["dimension_nucleo_D1"] = dimension(soluciones([D1]))

        esperadas = {
            (1, 2): S_(1, 1) + S_(2, 2) + S_(1, 3),
            (1, 3): S_(1, 2) + S_(2, 3),
            (2, 3): S_(2, 2) + S_(3, 3) + S_(1, 3),
        }
        for k in range(4, n + 1):
            esperadas[1, k] = S_(2, k)
            esperadas[2, k] = S_(1, k) + S_(3, k)
            esperadas[3, k] = S_(2, k)
        resultado["entradas_D2"] = all(
            iguales(L2[i - 1, j - 1], esperadas.get((i, j), 0))
            for i, j in pares)
    else:
        esperadas_D1 = {
            (1, 2): S_(1, 1) + S_(2, 2) + S_(1, 3),
            (1, 3): S_(1, 2) + S_(2, 3),
            (1, 4): S_(2, 4),
            (2, 3): S_(2, 2) + S_(3, 3) + S_(1, 3),
            (2, 4): S_(1, 4) + S_(3, 4),
            (3, 4): S_(2, 4),
        }
        esperadas_D2 = {
            (1, 2): S_(1, 3) + S_(1, 4) + S_(2, 4),
            (1, 3): S_(1, 2) + S_(3, 4),
            (1, 4): S_(1, 1) + S_(4, 4) + S_(1, 2),
            (2, 3): S_(2, 2) + S_(3, 3) + S_(3, 4),
            (2, 4): S_(2, 2) + S_(4, 4) + S_(1, 2) + S_(3, 4),
            (3, 4): S_(1, 3) + S_(2, 3) + S_(2, 4),
        }
        resultado["entradas_D1_D2"] = all(
            iguales(M[i - 1, j - 1], esperadas[i, j])
            for M, esperadas in ((L1, esperadas_D1), (L2, esperadas_D2))
            for i, j in pares)

    resultado["solucion_unica_nula"] = all(
        x == 0 for x in soluciones([D1, D2]))

    if n == 4:
        # Par del caso n >= 5 evaluado en n = 4.
        general = [entera(np.ones((n, n)) - np.eye(n)),
                   entera(_simetrica(n, [(1, 2), (2, 3)]))]
        testigo = sympy.zeros(n, n)
        for (i, j), valor in (((1, 2), 1), ((1, 4), 1),
                              ((2, 3), -1), ((3, 4), -1)):
            testigo[i - 1, j - 1] = testigo[j - 1, i - 1] = valor
        resultado["par_general_en_cuatro"] = (
            dimension(soluciones(general)) == 1
            and all(x == 0 for D in general for x in L(testigo, D)))
    return resultado


# --- Familias de grafos -----------------------------------------------------

def red_completa(n, lazos=False):
    return n, [(i, j) for i, j in pares_libres(n) if lazos or i != j]


def bipartita_completa(x, y):
    return x + y, [(i, x + j) for i in range(x) for j in range(y)]


def red_programa(q):
    """Agencia 0, intermediarios 1..q, empresa q+1."""
    return q + 2, [(0, k) for k in range(1, q + 1)] + [
        (k, q + 1) for k in range(1, q + 1)]


def red_programa_con_par_directo(q):
    n, aristas = red_programa(q)
    return n, aristas + [(0, q + 1)]


def estrella(q):
    return q + 1, [(0, k) for k in range(1, q + 1)]


def molino(k):
    n = 2 * k + 1
    return n, [(0, v) for v in range(1, n)] + [
        (2 * r + 1, 2 * r + 2) for r in range(k)]


# --- Red de la OCDE ---------------------------------------------------------

def carga_diferencias_ocde(carpeta_code):
    """Diferencias trimestrales de la red de la OCDE, en el orden del archivo."""
    return list(material.cargar_diferencias(carpeta_code))


def _escala_frobenius(n, dtype=float):
    """Factor por columna para pasar de entradas libres a Frobenius."""
    raiz = 1 / np.sqrt(dtype(2))
    return np.array([1 if p == q else raiz for p, q in pares_libres(n)],
                    dtype=dtype)


def _factores_r_ocde(diferencias):
    """Genera (m, R): factor R acumulado por QR con las primeras m diferencias."""
    n = diferencias[0].shape[0]
    _, aristas = red_completa(n)
    R = np.zeros((0, n * (n + 1) // 2))
    for m, D in enumerate(diferencias, start=1):
        R = np.linalg.qr(
            np.vstack([R, matriz_informacion(n, aristas, [D])]), mode="r")
        yield m, R


def resumen_ocde(diferencias):
    """Rango y condicionamiento en la red completa sin lazos.

    Las claves *_por_diferencias usan las primeras m diferencias.
    """
    n = diferencias[0].shape[0]
    ncol = n * (n + 1) // 2
    pares = pares_libres(n)
    escala = _escala_frobenius(n)
    total = len(diferencias)
    cortes = {m for m in (1, 2, 10) if m <= total} | {total}
    rango_por_diferencias, razon_frobenius_por_diferencias = {}, {}
    for m, R in _factores_r_ocde(diferencias):
        if m in cortes:
            rango_por_diferencias[m] = rango(R)
            if rango_por_diferencias[m] == ncol:
                s_m = np.linalg.svd(R * escala, compute_uv=False)
                razon_frobenius_por_diferencias[m] = float(s_m[-1] / s_m[0])
    _, s, Vt = np.linalg.svd(R)
    _, s_frob, Vt_frob = np.linalg.svd(R * escala)
    # Dirección del menor valor singular en coordenadas de Frobenius (norma 1).
    cuadrados_diagonales = np.array(
        [c ** 2 for (p, q), c in zip(pares, Vt_frob[-1]) if p == q])
    S_v = np.zeros((n, n))
    for (p, q), valor in zip(pares, Vt[-1]):
        S_v[p, q] = S_v[q, p] = valor
    delta = sum((D ** 2).sum(axis=1) for D in diferencias)
    diagonal = np.diag(S_v)
    return {
        "n": n,
        "m": len(diferencias),
        "rango": int(np.sum(s > 1e-9 * s[0])),
        "razon_entradas_libres": float(s[-1] / s[0]),
        "razon_siguiente": float(s[-2] / s[0]),
        "razon_frobenius": float(s_frob[-1] / s_frob[0]),
        "peso_diagonal": float((diagonal ** 2).sum() / (S_v ** 2).sum()),
        "indice_menor_delta": int(np.argmin(delta)),
        "indice_direccion_menor": int(np.argmax(np.abs(diagonal))),
        "cota_delta": float(np.sqrt(delta.min() / delta.max())),
        "condicion_entradas_libres": float(s[0] / s[-1]),
        "condicion_frobenius": float(s_frob[0] / s_frob[-1]),
        "razon_siguiente_frobenius": float(s_frob[-2] / s_frob[0]),
        "peso_una_varianza": float((diagonal ** 2).max() / (S_v ** 2).sum()),
        "peso_diagonal_frobenius": float(cuadrados_diagonales.sum()),
        "peso_una_varianza_frobenius": float(cuadrados_diagonales.max()),
        "rango_por_diferencias": rango_por_diferencias,
        "razon_frobenius_por_diferencias": razon_frobenius_por_diferencias,
    }


# --- Reproducibilidad de la red de la OCDE -----------------------------------

def huella_datos_ocde(carpeta_code):
    """Identificación del archivo de diferencias de la red de la OCDE."""
    relativa = Path("data") / "oecd" / material.ARCHIVO_DIFERENCIAS
    ruta = Path(carpeta_code) / relativa
    with open(ruta, "rb") as archivo:
        resumen = hashlib.file_digest(archivo, "sha256").hexdigest()
    with np.load(ruta, allow_pickle=False) as z:
        crudas = [z[clave] for clave in z.files]
    diferencias = carga_diferencias_ocde(carpeta_code)
    return {
        "archivo": relativa.as_posix(),
        "sha256": resumen,
        "sha256_esperado": SHA256_DIFERENCIAS_OCDE,
        "coincide": resumen == SHA256_DIFERENCIAS_OCDE,
        "diferencias": len(crudas),
        "n": int(crudas[0].shape[0]),
        "dtype": str(crudas[0].dtype),
        "simetricas": all(bool(np.array_equal(D, D.T)) for D in crudas),
        "diagonal_nula_en_archivo": all(
            not np.any(np.diag(D)) for D in crudas),
        "max_abs": float(max(np.abs(D).max() for D in diferencias)),
    }


def _svd_qr(diferencias):
    """Valores singulares por QR: (entradas libres, Frobenius, Vt Frobenius)."""
    for _, R in _factores_r_ocde(diferencias):
        pass
    escala = _escala_frobenius(diferencias[0].shape[0])
    s_libres = np.linalg.svd(R, compute_uv=False)
    _, s_frob, Vt_frob = np.linalg.svd(R * escala)
    return s_libres, s_frob, Vt_frob


def valores_singulares_ocde(diferencias):
    """Valores singulares, en orden decreciente, en los dos sistemas."""
    s_libres, s_frob, _ = _svd_qr(diferencias)
    return {"entradas_libres": s_libres, "frobenius": s_frob}


def _matriz_densa_ocde(diferencias, dtype=np.float64, frobenius=True):
    """Matriz de información completa en la red completa sin lazos."""
    n = diferencias[0].shape[0]
    _, aristas = red_completa(n)
    m_aristas = len(aristas)
    A = np.empty((len(diferencias) * m_aristas, n * (n + 1) // 2), dtype=dtype)
    escala = _escala_frobenius(n) if frobenius else 1.0
    for t, D in enumerate(diferencias):
        A[t * m_aristas:(t + 1) * m_aristas] = (
            matriz_informacion(n, aristas, [D]) * escala)
    return A


def _tripletas_ocde(diferencias):
    """Entradas no nulas (fila, columna, valor) en coordenadas libres."""
    n = diferencias[0].shape[0]
    _, aristas = red_completa(n)
    filas, columnas, valores = [], [], []
    for t, D in enumerate(diferencias):
        M = matriz_informacion(n, aristas, [D])
        i, j = np.nonzero(M)
        filas.append(i + t * len(aristas))
        columnas.append(j)
        valores.append(M[i, j])
    return (np.concatenate(filas), np.concatenate(columnas),
            np.concatenate(valores))


def _extremos(s):
    """s_max, s_min y razon de un conjunto de valores singulares."""
    s_max, s_min = float(np.max(s)), float(np.min(s))
    return {"s_max": s_max, "s_min": s_min, "razon": s_min / s_max}


def _cambio_relativo(valor, referencia):
    return float(abs(valor - referencia) / abs(referencia))


def estabilidad_ocde(diferencias):
    """Estabilidad numérica de los valores singulares de la red de la OCDE.

    Coordenadas de Frobenius salvo en razon_entradas_libres.
    """
    n = diferencias[0].shape[0]
    ncol = n * (n + 1) // 2
    s_libres_qr, s_qr, _ = _svd_qr(diferencias)
    rutas = {"qr": _extremos(s_qr)}
    rutas["qr"]["razon_entradas_libres"] = _extremos(s_libres_qr)["razon"]

    # Una sola matriz densa en memoria a la vez.
    A = _matriz_densa_ocde(diferencias, frobenius=False)
    s_libres = np.linalg.svd(A, compute_uv=False)
    A *= _escala_frobenius(n)
    U, s_directa, Vt = np.linalg.svd(A, full_matrices=False)
    del U
    v_max, v_min = Vt[0].copy(), Vt[-1].copy()
    del Vt
    rutas["directa"] = _extremos(s_directa)
    rutas["directa"]["razon_entradas_libres"] = _extremos(s_libres)["razon"]
    propios = np.linalg.eigvalsh(A.T @ A)
    rutas["gram"] = _extremos(np.sqrt(np.clip(propios, 0, None)))
    del A
    A32 = _matriz_densa_ocde(diferencias, dtype=np.float32)
    rutas["simple"] = _extremos(np.linalg.svd(A32, compute_uv=False))
    del A32

    razon = rutas["qr"]["razon"]

    def razon_qr(otras):
        return _extremos(_svd_qr(otras)[1])["razon"]

    generador = np.random.default_rng(0)
    ruidos = []
    for _ in diferencias:
        G = generador.standard_normal((n, n))
        ruidos.append(np.triu(G) + np.triu(G, 1).T)
    perturbaciones = {
        eps: _cambio_relativo(razon_qr(
            [D * (1 + eps * G) for D, G in zip(diferencias, ruidos)]), razon)
        for eps in (1e-12, 1e-8, 1e-4)}

    # Productos A v en precisión extendida con la matriz dispersa.
    filas, columnas, valores = _tripletas_ocde(diferencias)
    escala = _escala_frobenius(n, np.longdouble)
    valores = valores.astype(np.longdouble) * escala[columnas]
    nfilas = len(diferencias) * n * (n - 1) // 2

    def norma_producto(v):
        producto = np.zeros(nfilas, dtype=np.longdouble)
        np.add.at(producto, filas,
                  valores * v.astype(np.longdouble)[columnas])
        return np.sqrt(np.sum(producto ** 2))

    assert len(v_min) == ncol
    norma_min, norma_max = norma_producto(v_min), norma_producto(v_max)
    s_min = np.longdouble(rutas["directa"]["s_min"])
    s_max = np.longdouble(rutas["directa"]["s_max"])

    return {
        "rutas": rutas,
        "diferencia_relativa_maxima_qr_directa": float(
            np.max(np.abs(s_qr - s_directa) / s_directa)),
        "diferencia_relativa_razon": {
            ruta: _cambio_relativo(rutas[ruta]["razon"], razon)
            for ruta in ("directa", "gram", "simple")},
        "perturbaciones": perturbaciones,
        "escala": _cambio_relativo(
            razon_qr([D * 1e5 for D in diferencias]), razon),
        "residuos_precision_extendida": {
            "norma_Av_min": float(norma_min),
            "norma_Av_max": float(norma_max),
            "dif_rel_min": float(abs(norma_min - s_min) / s_min),
            "dif_rel_max": float(abs(norma_max - s_max) / s_max),
        },
        "epsilon_por_condicion": float(
            np.finfo(float).eps * rutas["qr"]["s_max"] / rutas["qr"]["s_min"]),
    }


def _texto_claves(valor):
    """Convierte a texto las claves de los diccionarios, recursivamente."""
    if isinstance(valor, dict):
        return {str(k): _texto_claves(v) for k, v in valor.items()}
    return valor


def guarda_ocde(carpeta_code, salida, estabilidad=None):
    """Escribe en `salida` los datos derivados de la red de la OCDE.

    El contenido deriva del material de los autores y no debe versionarse.
    `estabilidad` es el resultado de estabilidad_ocde, si ya se calculó.
    Devuelve la lista de rutas escritas.
    """
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    rutas = []

    def escribe_json(nombre, contenido):
        ruta = salida / nombre
        ruta.write_text(json.dumps(
            _texto_claves(contenido), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        rutas.append(ruta)

    diferencias = carga_diferencias_ocde(carpeta_code)
    n = diferencias[0].shape[0]
    pares = pares_libres(n)
    _, aristas = red_completa(n)
    escribe_json("ocde_datos.json", huella_datos_ocde(carpeta_code))
    escribe_json("ocde_resumen.json", resumen_ocde(diferencias))

    filas, columnas, valores = _tripletas_ocde(diferencias)
    ruta = salida / "ocde_operador.npz"
    np.savez_compressed(
        ruta, fila=filas, columna=columnas, valor=valores,
        forma=np.array([len(diferencias) * len(aristas), len(pares)]),
        pares_columna=np.array(pares),
        filas_t_i_j=np.array([(t, i, j) for t in range(len(diferencias))
                              for i, j in aristas]))
    rutas.append(ruta)

    s_libres, s_frob, Vt_frob = _svd_qr(diferencias)
    ruta = salida / "ocde_valores_singulares.csv"
    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write("indice,entradas_libres,frobenius\n")
        for k, (a, b) in enumerate(zip(s_libres, s_frob), start=1):
            archivo.write(f"{k},{float(a)!r},{float(b)!r}\n")
    rutas.append(ruta)

    S = np.zeros((n, n))
    for (p, q), valor in zip(pares, Vt_frob[-1] * _escala_frobenius(n)):
        S[p, q] = S[q, p] = valor
    S /= np.linalg.norm(S)
    diagonal = np.diag(S)
    if diagonal[np.argmax(np.abs(diagonal))] < 0:
        S = -S
    ruta = salida / "ocde_direccion_debil.csv"
    np.savetxt(ruta, S, delimiter=",", fmt="%.17g")
    rutas.append(ruta)

    if estabilidad is None:
        estabilidad = estabilidad_ocde(diferencias)
    escribe_json("ocde_estabilidad.json", estabilidad)
    return rutas


# --- Salida -----------------------------------------------------------------

def _tabla_familias():
    familias = [("completa con lazos", red_completa(4, lazos=True))]
    familias += [("completa sin lazos", red_completa(n)) for n in (3, 4, 46)]
    familias += [("un solo par", red_completa(2))]
    for q in range(1, 7):
        familias.append((f"K_{{2,{q}}}", red_programa(q)))
        familias.append((f"K_{{2,{q}}} + par directo",
                         red_programa_con_par_directo(q)))
    familias += [("K_{3,3}", bipartita_completa(3, 3)),
                 ("estrella q=4", estrella(4)),
                 ("molino k=3", molino(3))]
    print("Familias de grafos")
    print(f"{'grafo':<24}{'n':>4}{'libres':>8}{'b':>3}{'p2':>4}"
          f"{'teorico':>9}{'exacto':>8}")
    for nombre, (n, aristas) in familias:
        b, p2 = deficit_teorico(n, aristas)
        print(f"{nombre:<24}{n:>4}{n * (n + 1) // 2:>8}{b:>3}{p2:>4}"
              f"{rango_teorico(n, aristas):>9}{rango_exacto(n, aristas):>8}")


def _minimo_diferencias():
    print("\nNúmero mínimo de diferencias")
    print("Rango exacto, red completa sin lazos, par explícito")
    for n in range(4, 11):
        _, aristas = red_completa(n)
        M = matriz_informacion(n, aristas, par_red_completa_sin_lazos(n))
        print(f"n={n}: {rango_racional(M)} de {n * (n + 1) // 2}")
    n, aristas = red_completa(4)
    # Par del caso n >= 5 evaluado en n = 4.
    par = [np.ones((n, n)) - np.eye(n), _simetrica(n, [(1, 2), (2, 3)])]
    print(f"n=4 con el par del caso n >= 5: "
          f"{rango_racional(matriz_informacion(n, aristas, par))} de 10")
    print("Rango exacto, red completa con lazos, D = identidad")
    for n in range(2, 7):
        _, aristas = red_completa(n, lazos=True)
        M = matriz_informacion(n, aristas, [np.eye(n)])
        print(f"n={n}: {rango_racional(M)} de {n * (n + 1) // 2}")
    print("Rango exacto, K_{2,q}, diferencias explícitas")
    for q in range(1, 11):
        n, aristas = red_programa(q)
        diferencias = diferencias_explicitas_programa(q)
        M = matriz_informacion(n, aristas, diferencias)
        print(f"q={q}, m={len(diferencias)}: {rango_racional(M)} de "
              f"{rango_teorico(n, aristas)}")
    print("Mínimo con diferencias gaussianas (semilla 0) y mínimo teórico")
    for nombre, familia, grafo, valores in (
            ("estrella q", "estrella", estrella, range(1, 6)),
            ("K_{2,q}, q", "programa", red_programa, range(1, 9)),
            ("completa sin lazos n", "completa_sin_lazos", red_completa,
             range(3, 9)),
            ("completa con lazos n", "completa_con_lazos",
             lambda n: red_completa(n, lazos=True), range(2, 7))):
        for v in valores:
            print(f"{nombre}={v}: {diferencias_hasta_rango_maximo(*grafo(v))} "
                  f"(teórico {minimo_diferencias_teorico(familia, v)})")
    n, aristas = red_completa(46)
    for m in (1, 2):
        print(f"completa sin lazos n=46, m={m}: rango muestral "
              f"{rango_muestral(n, aristas, m)} de {rango_teorico(n, aristas)}")


def _comprobacion_simbolica():
    print("\nComprobación simbólica (sympy)")
    try:
        import sympy  # noqa: F401
    except ImportError:
        print("omitida: sympy no está instalado.")
        return
    for n in (4, 5, 6):
        print(f"n={n}: {comprobacion_simbolica(n)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--material", default=os.environ.get("JCS_CODE"), metavar="RUTA",
        help="carpeta code del material suplementario de Jalan et alii")
    parser.add_argument(
        "--salida", metavar="CARPETA",
        help="carpeta donde guardar los datos de la red de la OCDE (derivados "
             "del material; no versionar); requiere --material")
    args = parser.parse_args(argv)
    if args.salida and not args.material:
        parser.error("--salida requiere --material")
    _tabla_familias()
    _minimo_diferencias()
    _comprobacion_simbolica()
    if not args.material:
        print("\nRed de la OCDE omitida: pasar --material RUTA o definir JCS_CODE.")
        return
    print("\nRed de la OCDE")
    huella = huella_datos_ocde(args.material)
    print(f"archivo: {huella['archivo']}")
    print(f"sha256: {huella['sha256']} "
          f"({'coincide' if huella['coincide'] else 'NO coincide'} con el esperado)")
    for clave, valor in resumen_ocde(carga_diferencias_ocde(args.material)).items():
        print(f"{clave}: {valor:.6g}" if isinstance(valor, float)
              else f"{clave}: {valor}")
    if args.salida:
        print("\nDatos guardados de la red de la OCDE")
        for ruta in guarda_ocde(args.material, args.salida):
            print(ruta)
        for titulo, nombre in (("Huella de datos", "ocde_datos.json"),
                               ("Estabilidad", "ocde_estabilidad.json")):
            print(f"\n{titulo} ({nombre})")
            print((Path(args.salida) / nombre).read_text(encoding="utf-8"),
                  end="")


if __name__ == "__main__":
    main()
