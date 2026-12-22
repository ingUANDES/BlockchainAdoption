"""Verificación numérica de la identificación de Sigma con aristas prohibidas.

Para un grafo de aristas permitidas E, calcula el rango de la aplicación
S -> L_S, con L_S(D) = P_E(S D + D S) y D en Sym_E, y lo compara con el valor
del teorema n(n+1)/2 - b(G) - p2(G), donde b(G) es el número de componentes
bipartitas sin lazos y p2(G) el número de pares de agentes distintos sin
contraparte común. Calcula además el número de diferencias gaussianas con que
se alcanza ese rango; el número mínimo de diferencias de la red completa (con y
sin lazos), la estrella y K_{2,q}, con rangos exactos sobre los racionales para
los testigos explícitos; y el condicionamiento de la matriz de información en la
red de la OCDE, por número de diferencias y por coordenadas.

Sustenta las Proposiciones «Número mínimo de diferencias» y «Número mínimo de
diferencias en K_{2,q}», la Tabla «Déficit en familias de grafos» y la
Observación «Rango completo y condicionamiento del objetivo en la red de la
OCDE» de paper/articuloA/secciones/identificacion.tex (issue #14 de
ingUANDES/BlockchainAdoption).

Ejecución desde la raíz del repositorio:

    python code/articuloA/identificacion_rangos.py [--material RUTA]

El material suplementario de Jalan, Chakrabarti y Sarkar (2024, Operations
Research, https://doi.org/10.1287/opre.2022.0678) no se versiona: RUTA es la
carpeta `code` de ese material. Si se omite, se usa la variable de entorno
JCS_CODE.
"""

import argparse
import os
from fractions import Fraction
from pathlib import Path

import numpy as np

ARCHIVO_OCDE = Path("data") / "oecd" / "oecd_diffs_scaled_1eminus5.npz"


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
    with np.load(Path(carpeta_code) / ARCHIVO_OCDE, allow_pickle=False) as z:
        return [np.asarray(z[clave], dtype=float) for clave in z.files]


def resumen_ocde(diferencias):
    """Rango y condicionamiento en la red completa sin lazos.

    Las claves *_por_diferencias usan las primeras m diferencias.
    """
    n = diferencias[0].shape[0]
    _, aristas = red_completa(n)
    ncol = n * (n + 1) // 2
    pares = pares_libres(n)
    escala = np.array([1.0 if p == q else 1 / np.sqrt(2) for p, q in pares])
    total = len(diferencias)
    cortes = {m for m in (1, 2, 10) if m <= total} | {total}
    rango_por_diferencias, razon_frobenius_por_diferencias = {}, {}
    R = np.zeros((0, ncol))
    for m, D in enumerate(diferencias, start=1):
        R = np.linalg.qr(
            np.vstack([R, matriz_informacion(n, aristas, [D])]), mode="r")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--material", default=os.environ.get("JCS_CODE"), metavar="RUTA",
        help="carpeta code del material suplementario de Jalan et alii")
    args = parser.parse_args(argv)
    _tabla_familias()
    _minimo_diferencias()
    if not args.material:
        print("\nRed de la OCDE omitida: pasar --material RUTA o definir JCS_CODE.")
        return
    print("\nRed de la OCDE")
    for clave, valor in resumen_ocde(carga_diferencias_ocde(args.material)).items():
        print(f"{clave}: {valor:.6g}" if isinstance(valor, float)
              else f"{clave}: {valor}")


if __name__ == "__main__":
    main()
