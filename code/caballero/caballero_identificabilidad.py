"""Rango de la información del estimador de la Proposición 1 de Jalan.

Responde una sola pregunta, a saber cuántas de las $n(n+1)/2$ entradas libres
de $\\Sigma$ quedan determinadas por las ecuaciones que el estimador escribe
sobre las aristas observables de una topología dada.

El estimador actúa sobre el residuo $\\Sigma\\,\\Delta W + \\Delta W\\,\\Sigma$
evaluado en las aristas permitidas, donde $\\Delta W = W(t+1) - W(t)$. Ese
residuo es lineal en $\\Sigma$, por lo tanto basta con armar la matriz del mapa
y medir su rango. La matriz es identificable cuando el rango iguala el número
de entradas libres, o cuando falta una sola dirección y la traza no es nula,
ya que la normalización $\\operatorname{tr}(\\Sigma) = 1$ sólo puede fijar una.

Reproduce las dos tablas de la Sección 3 del documento. Ejecutar con

    python code/caballero/caballero_identificabilidad.py

No depende del resto del paquete ni de datos, de modo que corre tal cual.
"""

import numpy as np

#: Períodos simulados. Cada uno aporta una $\Delta W$ genérica distinta. El
#: rango satura muy por debajo de este número, según verifica
#: ``periodos_hasta_saturar``.
N_PERIODOS = 60

#: Semilla de las $\Delta W$ genéricas. El rango no depende de ella, lo que
#: ``main`` comprueba sobre tres semillas antes de imprimir las tablas.
SEMILLA = 0


def entradas_libres(n):
    """Pares $(i,j)$ con $i \\le j$, es decir las entradas libres de $\\Sigma$."""
    return [(i, j) for i in range(n) for j in range(i, n)]


def rango_informacion(n, aristas, n_periodos=N_PERIODOS, semilla=SEMILLA):
    """Rango del mapa $\\Sigma \\mapsto (\\Sigma\\,\\Delta W + \\Delta W\\,\\Sigma)$.

    ``aristas`` es la lista de pares observables. $\\Delta W$ se toma simétrica
    y soportada sólo en esas aristas, puesto que un contrato prohibido no
    cambia de tamaño, y el residuo se evalúa sólo en esas mismas aristas, dado
    que el estimador no dispone de ecuación donde no hay contrato.

    Entrega ``(rango, grados_de_libertad)``.
    """
    rng = np.random.default_rng(semilla)
    pares = entradas_libres(n)
    # Una base del espacio de matrices simétricas, evaluada una sola vez.
    base = []
    for (p, q) in pares:
        E = np.zeros((n, n))
        E[p, q] = E[q, p] = 1.0
        base.append(E)
    filas = []
    for _ in range(n_periodos):
        dW = np.zeros((n, n))
        for (i, j) in aristas:
            dW[i, j] = dW[j, i] = rng.normal()
        for (i, j) in aristas:
            filas.append([(E @ dW + dW @ E)[i, j] for E in base])
    return np.linalg.matrix_rank(np.array(filas), tol=1e-9), len(pares)


def topologia_programa(k):
    """CORFO (0), $k$ intermediarios y la MiPyME (último), sin arista directa.

    Es la red que entregan los registros de CORFO. Es bipartita, con CORFO y
    la MiPyME de un lado y los intermediarios del otro.
    """
    n = k + 2
    mipyme = n - 1
    aristas = ([(0, i) for i in range(1, 1 + k)] +
               [(i, mipyme) for i in range(1, 1 + k)])
    return n, aristas


def topologia_alternativa(k):
    """La misma red más la arista entre CORFO y la MiPyME.

    Es la red Alternativa del modelo dual, que habilita justamente el par que
    el mandato de segundo piso separa.
    """
    n, aristas = topologia_programa(k)
    return n, aristas + [(0, n - 1)]


def periodos_hasta_saturar(n, aristas, maximo=20, semilla=SEMILLA):
    """Menor número de períodos con que el rango alcanza su valor máximo."""
    objetivo = rango_informacion(n, aristas, N_PERIODOS, semilla)[0]
    for m in range(1, maximo + 1):
        if rango_informacion(n, aristas, m, semilla)[0] == objetivo:
            return m, objetivo
    return None, objetivo


def tabla(ks=range(1, 7)):
    """Filas ``(k, n, dof, rango_T, deficit_T, rango_A, deficit_A)``."""
    filas = []
    for k in ks:
        n, aT = topologia_programa(k)
        _, aA = topologia_alternativa(k)
        rT, dof = rango_informacion(n, aT)
        rA, _ = rango_informacion(n, aA)
        filas.append((k, n, dof, rT, dof - rT, rA, dof - rA))
    return filas


def main():
    print("Rango de la informacion del estimador de la Proposicion 1\n")

    # El rango es una propiedad de la topologia y no de las DeltaW simuladas.
    for semilla in (0, 1, 2026):
        n, aT = topologia_programa(3)
        _, aA = topologia_alternativa(3)
        rT = rango_informacion(n, aT, semilla=semilla)[0]
        rA = rango_informacion(n, aA, semilla=semilla)[0]
        print(f"  control k=3, semilla {semilla:>4}: rango T = {rT}, rango A = {rA}")

    print(f"\n{'k':>2} {'n':>2} {'g.l.':>5} | {'rango':>6} {'deficit':>8} |"
          f" {'rango':>6} {'deficit':>8} | identificable")
    print(f"{'':>2} {'':>2} {'':>5} | {'red Tradicional':>15}        |"
          f" {'red Alternativa':>15}       |")
    for (k, n, dof, rT, dT, rA, dA) in tabla():
        ident = "Si" if dA == 0 else ("Si (con traza)" if dA == 1 else "No")
        print(f"{k:>2} {n:>2} {dof:>5} | {rT:>6} {dT:>8} | {rA:>6} {dA:>8} | {ident}")

    print("\nPeriodos necesarios para alcanzar el rango maximo")
    for k in (1, 3):
        n, aT = topologia_programa(k)
        _, aA = topologia_alternativa(k)
        mT, oT = periodos_hasta_saturar(n, aT)
        mA, oA = periodos_hasta_saturar(n, aA)
        print(f"  k={k} (n={n}): red Tradicional {mT} periodo(s) para rango {oT}, "
              f"red Alternativa {mA} periodo(s) para rango {oA}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# La normalización de la traza no identifica (observación A1, 14-dic-2026)
# ---------------------------------------------------------------------------
def nucleo(n, aristas, n_periodos=N_PERIODOS, semilla=SEMILLA, tol=1e-9):
    """Base del núcleo del mapa del residuo, como matrices simétricas.

    El estimador minimiza un residuo homogéneo en $\\Sigma$, de modo que toda
    dirección del núcleo lo anula con cualquier dato. Si alguna tiene traza no
    nula, la normalización $\\operatorname{tr}(\\Sigma) = 1$ no la descarta:
    la elige. Por eso agregar la fila de la traza sube el rango formal sin
    agregar información sobre $\\Sigma$.
    """
    rng = np.random.default_rng(semilla)
    pares = entradas_libres(n)
    base = []
    for (p, q) in pares:
        E = np.zeros((n, n))
        E[p, q] = E[q, p] = 1.0
        base.append(E)
    filas = []
    for _ in range(n_periodos):
        dW = np.zeros((n, n))
        for (i, j) in aristas:
            dW[i, j] = dW[j, i] = rng.normal()
        for (i, j) in aristas:
            filas.append([(E @ dW + dW @ E)[i, j] for E in base])
    _, s, vt = np.linalg.svd(np.array(filas))
    r = int((s > tol * s[0]).sum())
    return [sum(c * E for c, E in zip(v, base)) for v in vt[r:]]


def direccion_de_traza_en_el_nucleo(n, aristas):
    """La dirección del núcleo con traza uno, si existe, o ``None``.

    En la cadena de tres agentes es $\\operatorname{diag}(1, -1, 1)$ más
    cualquier combinación de $\\Sigma_{12}$ y $\\Sigma_{23}$, que tampoco entran
    al residuo. Tiene una varianza negativa, de modo que no es una matriz de
    covarianzas válida.
    """
    N = nucleo(n, aristas)
    trazas = np.array([np.trace(D) for D in N])
    if np.abs(trazas).max() < 1e-9:
        return None
    k = int(np.argmax(np.abs(trazas)))
    D = N[k] / trazas[k]
    # se deja la parte diagonal, que es la que la traza fija
    return np.diag(np.diag(D))
