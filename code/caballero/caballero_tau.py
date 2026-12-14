"""Beneficio de transparencia tau: cuánto haría falta y qué dice la ELE-5.

Dos cálculos, que respaldan el párrafo «El beneficio de transparencia que
compensaría la fricción» del capítulo 4 (tab:tau-compensacion).

1. ``tau_compensacion`` busca el tau con el que la fracción recuperada llega a
   uno, es decir con el que la red Alternativa devuelve todo el bienestar que el
   mandato destruye, para cada fricción y cada matriz de covarianzas.

2. ``regresion_ele5`` compara la tasa del crédito de mayor monto de 2017 entre
   MiPyMEs con y sin trámites bancarios por internet, en los microdatos públicos
   de la ELE-5 (BBDD-ELE5-Formato-Texto.csv, Ministerio de Economía, 2019). Los
   microdatos no se versionan; la ruta se pasa como argumento.

Uso: python caballero_tau.py [ruta/a/BBDD-ELE5-Formato-Texto.csv]
"""
import sys

import numpy as np
import pandas as pd

import caballero_caso_chileno as cc
import caballero_contrafactual_mandato as cm

#: Punto central de los intervalos de tasas, el mismo de las pruebas.
RW = float(np.mean(cm.REJILLA["r_w"]))
RS = float(np.mean(cm.REJILLA["r_s"]))
G = 0.5 * (RS - RW)


def tau_compensacion(Sigma, M, lambda_A, hi=0.3, iteraciones=60):
    """tau con el que la fracción recuperada vale uno, por bisección."""
    lo = 0.0
    for _ in range(iteraciones):
        mid = 0.5 * (lo + hi)
        if cm.fraccion_recuperada(Sigma, M, lambda_A, mid)["fraccion"] < 1:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def tabla_tau():
    M = cm.construir_M3(RW, RS, G)
    lams = (cc.LAMBDA_A_RANGO[0], cc.LAMBDA_A_PROPUESTO, cc.LAMBDA_A_RANGO[1])
    return {nom: [tau_compensacion(S, M, lam) for lam in lams]
            for nom, S in cm.sigmas3().items()}


def tabla_tau_tramos(Sigma=None):
    """tau de compensación por tramo, en las dos cotas de lambda_A y su punto
    medio, con el caso base de la matriz de covarianzas. Es la que reporta
    tab:tau-compensacion desde el 13-dic-2026."""
    M = cm.construir_M3(RW, RS, G)
    S = cm.sigma_identidad() if Sigma is None else Sigma
    return {tramo: [tau_compensacion(S, M, lam) for lam in (lo, (lo + hi) / 2, hi)]
            for tramo, (lo, hi) in cc.LAMBDA_A_POR_TRAMO.items()}


def _wls_hc1(d, y, xs, efectos):
    d = d.dropna(subset=[y] + xs + ["w"])
    X = d[xs].astype(float)
    for f in efectos:
        X = X.join(pd.get_dummies(d[f].astype(str), prefix=f,
                                  drop_first=True).astype(float))
    X.insert(0, "const", 1.0)
    Xv, yv, wv = X.values, d[y].values.astype(float), d["w"].values
    XtW = Xv.T * wv
    b = np.linalg.solve(XtW @ Xv, XtW @ yv)
    e = yv - Xv @ b
    n, k = Xv.shape
    pan = np.linalg.inv(XtW @ Xv)
    u = Xv * (wv * e)[:, None]
    V = pan @ (u.T @ u) @ pan * n / (n - k)
    return n, b[1], float(np.sqrt(V[1, 1]))


def regresion_ele5(ruta):
    """Diferencia de tasa anual, en puntos, por tener banca en línea.

    En la base, Tamano 5 es Micro y 2 a 4 son Pequeña y Mediana. La tasa
    mensual se anualiza con interés compuesto y a los créditos en UF se les
    suma la inflación de 2017, 2,3 por ciento.
    """
    df = pd.read_csv(ruta, encoding="latin-1", low_memory=False)
    D = pd.DataFrame({"w": df["FE_transversal"].astype(float),
                      "Tamano": df["Tamano"],
                      "sector": df["CIIU_final"].astype(str).str[0]})
    D["online"] = ((df["J030"] == 1) & (df["J023"] != 1)).astype(float)
    D["banco"] = (df["B052"] == 1).astype(float)
    r = df["B066"].astype(float)
    D["tasa"] = np.where(df["B067"] == 1, ((1 + r / 100) ** 12 - 1) * 100,
                         np.where(df["B068"] == 1, r, np.nan))
    D.loc[df["B063"] == 1, "tasa"] += 2.3
    D["lmonto"] = np.log(df["B103"].where(df["B103"] > 0))
    D["plazo"] = df["B065"].astype(float)
    ok = (df["Tamano"].isin([2, 3, 4, 5]) & ((df["B061"] == 1) | (df["B063"] == 1))
          & D["tasa"].notna() & df["B069"].ne(1))
    base = D[ok]
    xs = ["online", "lmonto", "plazo", "banco"]
    out = {"MiPyME": _wls_hc1(base, "tasa", xs, ("sector", "Tamano")),
           "Micro": _wls_hc1(base[base["Tamano"] == 5], "tasa", xs, ("sector",))}
    return out


if __name__ == "__main__":
    for nom, fila in tabla_tau().items():
        print(f"{nom:13s} tau de compensación (% anual):",
              "  ".join(f"{100 * t:.2f}" for t in fila))
    print("Caso base, identidad, por tramo (cota inferior, punto medio, superior):")
    for tramo, fila in tabla_tau_tramos().items():
        print(f"  {tramo:8s}", "  ".join(f"{100 * t:.2f} %" for t in fila))
    if len(sys.argv) > 1:
        for nom, (n, b, se) in regresion_ele5(sys.argv[1]).items():
            print(f"{nom:7s} n={n}  diferencia {b:+.2f} pp  IC95 "
                  f"[{b - 1.96 * se:+.2f}, {b + 1.96 * se:+.2f}]  "
                  f"efecto mínimo detectable {2.8 * se:.1f} pp")
