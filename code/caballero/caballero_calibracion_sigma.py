"""Calibración de la matriz de covarianzas Sigma por las dos vías de Jalan.

Respalda la Sección c3:sigma-calibracion. Jalan, Chakrabarti y Sarkar
(arXiv:2212.06808v3) ofrecen dos formas de obtener Sigma.

  Vía A, desde retornos (su Sección 2.3 y Teorema 5). Sigma es la covarianza
         de los retornos de los agentes, estimada con series históricas, como
         en su aplicación con los retornos de Fama-French (Apéndice B.1). No
         necesita que el contrato entre dos agentes exista, de modo que en
         principio alcanza también al par prohibido.
  Vía B, desde los contratos (Sección 2.4, Proposición 1, y Observación 3 del
         Apéndice A.11 para aristas prohibidas). En la red bipartita del
         programa solo ve Sigma_13 y dos sumas de varianzas, según
         c3:identificabilidad.

Este script calcula lo que cada vía entrega con los datos públicos.

  1. Vía A para Sigma_23, IFNB--MiPyME. Índices de provisiones por riesgo de
     crédito de la CMF, mensuales de 2009 a 2026. El IFNB se representa con el
     total de las cooperativas de ahorro y crédito supervisadas (y aparte su
     cartera comercial) y la MiPyME con la cartera comercial que los bancos
     evalúan en forma grupal. Se correlacionan los cambios mensuales y
     trimestrales, no los niveles, excluyendo las ventanas que cruzan los dos
     cambios de norma contable (cooperativas en enero de 2017, bancos en enero
     de 2022). Intervalos por remuestreo en bloques de 12 meses.
  2. Vía A para Sigma_12 y Sigma_13. Índice de provisión de la cartera de
     préstamos de intermediación financiera de CORFO, de sus estados
     financieros auditados 2016 a 2023 (antes de 2016 el formato contable no es
     comparable), contra los valores de diciembre de las series de la CMF.
     Intervalos por la transformación de Fisher.
  3. Vía B para el signo de Sigma_13. Con las varianzas iguales que usa el
     trabajo, las dos cuentas de la Proposición 1 dejan una sola incógnita, y
     su estimador cerrado es rho_13 = -4 sum(ab) / sum(a^2 + b^2), con a y b los
     cambios anuales de los saldos CORFO--IFNB e IFNB--MiPyME de la Figura 3.3.

Los datos van versionados en dos CSV pequeños. Los archivos originales no se
versionan por su tamaño, pero las funciones ``extraer_cmf`` y las fuentes de
``CORFO_ANUAL`` permiten rehacerlos.

Uso, desde la raíz del repositorio

    python code/caballero/caballero_calibracion_sigma.py
"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
CSV_CMF = AQUI / "caballero_sigma_cmf_mensual.csv"
CSV_CORFO = AQUI / "caballero_sigma_corfo_anual.csv"

#: Cambios de norma contable de la CMF. Las ventanas de cambio que los cruzan
#: no se usan.
QUIEBRES = (pd.Timestamp("2017-01-01"), pd.Timestamp("2022-01-01"))

#: Semilla del remuestreo. No tiene contenido, solo fija el sorteo.
SEMILLA = 2026

# --------------------------------------------------------------- datos CORFO
#: Préstamos de intermediación financiera de CORFO Matriz (corriente y no
#: corriente) y su provisión o deterioro acumulado, en miles de pesos. Cada año
#: se toma del estado financiero auditado de ese mismo año, balance general y
#: Nota 8. Fuente, CORFO, Informes públicos, «Estados Financieros Auditados»,
#: https://www.corfo.gob.cl/sites/cpp/informespublicos/ (consultado el
#: 13-dic-2026). Los de 2024 y 2025 están en repositoriodigital.corfo.cl, que
#: no permitió la descarga.
CORFO_ANUAL = {
    # año: (préstamos corr., préstamos no corr., deterioro corr., deterioro no corr., fuente)
    2016: (65_536_312, 709_879_303, 18_123_147, 28_820_463, "EEFF 2016, p. 6"),
    2017: (119_980_444, 653_983_415, 6_355_766, 34_670_948, "EEFF 2017 y 2016, p. 6"),
    2018: (64_239_605, 619_442_611, 8_526_543, 82_328_082, "EEFF 2018 y 2017, p. 5"),
    2019: (76_092_491, 647_383_715, 12_567_784, 107_067_199, "EEFF 2019 y 2018, p. 5"),
    2020: (149_098_114, 674_844_019, 21_259_957, 96_248_161, "EEFF 2020 y 2019, p. 5"),
    2021: (149_379_724, 749_303_140, 19_764_116, 99_162_776, "EEFF 2022 y 2021, p. 5"),
    2022: (133_979_420, 791_151_792, 26_126_938, 154_367_656, "EEFF 2022 y 2021, p. 5"),
    2023: (108_229_975, 946_198_233, 21_185_960, 185_217_797,
           "EEFF 2023 y 2022, p. 6 y Nota 10, pp. 51-53"),
}

# ------------------------------------------------------------- panel W (vía B)
#: Saldos al 31 de diciembre, miles de millones de pesos, de la Figura 3.3.
ANIOS_PANEL = np.arange(2018, 2025)
W12 = np.array([14.2, 14.3, 122.3, 114.6, 50.2, 112.1, 91.6])
W23 = np.array([15.2, 16.4, 45.8, 117.6, 57.3, 86.9, 122.5])


# ============================================================ extracción CMF
_MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5,
          "junio": 6, "julio": 7, "agosto": 8, "septiembre": 9,
          "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}


def _numeros(fila):
    out = []
    for c in fila:
        try:
            v = float(str(c).replace(",", "."))
            if np.isfinite(v):
                out.append(v)
        except ValueError:
            pass
    return out


def extraer_cmf(dir_coop, dir_bancos):
    """Rehace ``caballero_sigma_cmf_mensual.csv`` desde los archivos mensuales.

    Los archivos se bajan de los Reportes Financieros Mensuales de la CMF,
    familias «Índices de provisiones por Riesgo de Crédito en Cooperativas» e
    «Indicadores de Provisiones por Riesgo de Crédito de Bancos», con la forma
    https://www.cmfchile.cl/portal/estadisticas/617/articles-<id>_recurso_1.xlsx
    (o .xls en los años antiguos). Cada archivo se nombra
    ``<año>_<mes>_<id>.<ext>``, con el mes en palabras.

    Cooperativas, primera hoja de datos, fila del total, primeras dos cifras,
    que son el índice total y el comercial. Bancos, la hoja cuyo encabezado
    tiene la columna «Colocaciones comerciales grupales», fila «Sistema
    Bancario», en esa columna.
    """
    def fecha(f):
        a, m = f.stem.split("_")[:2]
        mm = _MESES.get(m.lower()) or next(v for k, v in _MESES.items() if k[:3] == m.lower()[:3])
        return pd.Timestamp(int(a), mm, 1)

    def leer(f, hoja):
        try:
            return pd.read_excel(f, sheet_name=hoja, header=None, dtype=object)
        except ValueError:
            import openpyxl
            wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
            ws = wb[hoja] if isinstance(hoja, str) else wb.worksheets[hoja]
            return pd.DataFrame([list(r) for r in ws.iter_rows(values_only=True)])

    def coop(f):
        for _, r in leer(f, 1).iterrows():
            v = [c for c in r.tolist() if pd.notna(c)]
            if v and isinstance(v[0], str) and re.match(r"\s*(total|sistema)", v[0], re.I):
                n = _numeros(v[1:])
                if len(n) >= 2:
                    return n[0], n[1]
        return np.nan, np.nan

    def bancos(f):
        for hoja in pd.ExcelFile(f).sheet_names:
            d = leer(f, hoja)
            top = d.head(14)
            titulo = " ".join(str(v) for v in top.values.ravel() if isinstance(v, str))
            if re.search("CONTINGENTE|RENEGOCI", titulo, re.I):
                continue
            pos = None
            for i in range(len(top)):
                for j, c in enumerate(top.iloc[i]):
                    if isinstance(c, str) and re.search(r"COMERCIALES\s+GRUPALES", c, re.I):
                        pos = j
            if pos is None:
                continue
            for _, r in d.iterrows():
                if any(isinstance(c, str) and re.match(r"\s*Sistema Bancario", c)
                       for c in r.tolist()[:2]):
                    n = _numeros([r.iloc[pos]])
                    return (n[0] if n else np.nan), hoja
        return np.nan, None

    C = pd.DataFrame([dict(fecha=fecha(f), **dict(zip(("coop_total", "coop_comercial"), coop(f))))
                      for f in sorted(Path(dir_coop).iterdir())]).groupby("fecha").first()
    B = pd.DataFrame([dict(fecha=fecha(f), **dict(zip(("banca_comercial_grupal", "hoja"), bancos(f))))
                      for f in sorted(Path(dir_bancos).iterdir())]).groupby("fecha").first()
    return C.join(B, how="outer").sort_index()


# ================================================================ vía A, CMF
def _bootstrap(a, b, bloque, n=4000, rng=None):
    z = pd.concat([a, b], axis=1).dropna().values
    m = len(z)
    r = float(np.corrcoef(z.T)[0, 1])
    rng = rng or np.random.default_rng(SEMILLA)
    sal = []
    for _ in range(n):
        ini = rng.integers(0, m - bloque + 1, int(np.ceil(m / bloque)))
        idx = np.concatenate([np.arange(s, s + bloque) for s in ini])[:m]
        sal.append(np.corrcoef(z[idx].T)[0, 1])
    lo, hi = np.percentile(sal, [2.5, 97.5])
    return r, float(lo), float(hi), m


def via_a_sigma23(ruta=CSV_CMF):
    """Correlación de los cambios de los índices de cooperativas y de la
    cartera comercial grupal, en ocho variantes. Devuelve un DataFrame."""
    S = pd.read_csv(ruta, parse_dates=["fecha"]).set_index("fecha")
    X = S[["coop_total", "coop_comercial", "banca_comercial_grupal"]].astype(float)
    X = X.loc["2009-01-01":].asfreq("MS")
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for k, nombre in ((1, "mensual"), (3, "trimestral")):
        d = X.diff(k)
        for q in QUIEBRES:
            d.loc[(d.index >= q) & (d.index < q + pd.DateOffset(months=k))] = np.nan
        if k > 1:
            d = d.iloc[::k]
        for proxy in ("coop_total", "coop_comercial"):
            for periodo, sl in (("2009-2026", slice(None)), ("2011-2026", slice("2011-01-01", None))):
                r, lo, hi, n = _bootstrap(d.loc[sl, proxy], d.loc[sl, "banca_comercial_grupal"],
                                          max(1, 12 // k), rng=rng)
                filas.append(dict(cambio=nombre, proxy_ifnb=proxy, periodo=periodo,
                                  n=n, rho=r, ic95_inf=lo, ic95_sup=hi))
    return pd.DataFrame(filas)


# ============================================================== vía A, CORFO
def serie_corfo():
    """Índice de provisión de CORFO, en porcentaje de su cartera de préstamos."""
    C = pd.DataFrame([(a, *v) for a, v in CORFO_ANUAL.items()],
                     columns=["anio", "prest_c", "prest_nc", "det_c", "det_nc", "fuente"])
    C["indice_corfo"] = 100 * (C.det_c + C.det_nc) / (C.prest_c + C.prest_nc)
    return C.set_index("anio")


def _fisher(x, y):
    from scipy import stats
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    n = len(x)
    r = float(np.corrcoef(x, y)[0, 1])
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(np.arctanh(r) + np.array([-1.96, 1.96]) * se)
    return dict(n=n, rho=r, ic95_inf=float(lo), ic95_sup=float(hi),
                p=float(stats.pearsonr(x, y).pvalue))


def via_a_corfo(ruta=CSV_CMF):
    """Sigma_12 y Sigma_13 con el índice de CORFO, en tres maneras de tomar
    las series de la CMF y con o sin los cambios que cruzan un quiebre."""
    S = pd.read_csv(ruta, parse_dates=["fecha"]).set_index("fecha")
    X = S[["coop_total", "coop_comercial", "banca_comercial_grupal"]].astype(float)
    C = serie_corfo()[["indice_corfo"]]
    dic = X[X.index.month == 12].copy()
    dic.index = dic.index.year
    nov17 = X.loc["2017-11-01", "banca_comercial_grupal"]
    ene18 = X.loc["2018-01-01", "banca_comercial_grupal"]
    variantes = {}
    for nombre, valor in (("diciembre, 2017 con noviembre", nov17),
                          ("diciembre, 2017 con enero de 2018", ene18)):
        V = C.join(dic, how="left")
        V.loc[2017, "banca_comercial_grupal"] = valor
        variantes[nombre] = V
    prom = X.groupby(X.index.year).mean()
    variantes["promedio anual"] = C.join(prom, how="left")
    filas = []
    for nombre, V in variantes.items():
        d = V.diff().iloc[1:]
        for quiebres in ("excluidos", "incluidos"):
            mc = (d.index != 2017) if quiebres == "excluidos" else np.ones(len(d), bool)
            mb = (d.index != 2022) if quiebres == "excluidos" else np.ones(len(d), bool)
            for entrada, col, m in (("Sigma12", "coop_total", mc),
                                    ("Sigma12", "coop_comercial", mc),
                                    ("Sigma13", "banca_comercial_grupal", mb)):
                filas.append(dict(serie=nombre, quiebres=quiebres, entrada=entrada,
                                  proxy=col, **_fisher(d.indice_corfo[m], d[col][m])))
    return pd.DataFrame(filas)


# ======================================================== vía B, signo de S13
def via_b_rho13(idx=None):
    """rho_13 de la Proposición 1 con varianzas iguales, sobre las transiciones
    ``idx`` del panel (todas por defecto)."""
    a, b = np.diff(W12), np.diff(W23)
    idx = np.arange(len(a)) if idx is None else np.asarray(idx)
    return float(-4 * np.sum(a[idx] * b[idx]) / np.sum(a[idx] ** 2 + b[idx] ** 2))


def via_b_robustez():
    n = len(W12) - 1
    out = {"todas": via_b_rho13()}
    for k in (n - 1, n - 2):
        v = [via_b_rho13(c) for c in itertools.combinations(range(n), k)]
        out[f"{k} de {n}"] = (min(v), max(v))
    a, b = np.diff(W12), np.diff(W23)
    out["correlacion de los cambios a y b"] = float(np.corrcoef(a, b)[0, 1])
    return out


def main():
    pd.set_option("display.width", 140)
    print("1. Vía A, Sigma_23 IFNB--MiPyME, series CMF")
    R = via_a_sigma23()
    print(R.round(3).to_string(index=False))
    rr = R
    print(f"   estimaciones de {rr.rho.min():+.3f} a {rr.rho.max():+.3f}; "
          f"margen conjunto de {rr.ic95_inf.min():+.3f} a {rr.ic95_sup.max():+.3f}")

    print("\n2. Vía A, Sigma_12 y Sigma_13 con el índice de CORFO")
    C = serie_corfo()
    print(C[["indice_corfo", "fuente"]].round(3).to_string())
    V = via_a_corfo()
    print(V.round(2).to_string(index=False))

    print("\n3. Vía B, Proposición 1 con varianzas iguales, signo de Sigma_13")
    for k, v in via_b_robustez().items():
        print(f"   {k}: {v}")
    return R, V


if __name__ == "__main__":
    serie_corfo().to_csv(CSV_CORFO)
    sys.exit(0 if main() else 0)


# ================================ vía B sin imponer varianzas iguales (A1)
def via_b_traza_uno(idx=None, n_inicios=40, semilla=0):
    """Estimador de la Proposición 1 con traza uno y Sigma semidefinida
    positiva, sin imponer varianzas iguales, en la cadena de tres agentes.

    Incógnitas $(\\Sigma_{11}, \\Sigma_{22}, \\Sigma_{33}, \\Sigma_{13})$;
    $\\Sigma_{12}$ y $\\Sigma_{23}$ no entran al residuo y se fijan en cero, que
    es el valor que más holgura deja a la restricción semidefinida. Existe para
    mostrar que la normalización de la traza no identifica las varianzas: la
    dirección $\\operatorname{diag}(1,-1,1)$ anula el residuo con cualquier
    dato, de modo que el estimador empuja la varianza del intermediario al
    borde, $\\Sigma_{22} = 0$, en vez de estimarla.
    """
    from scipy.optimize import minimize
    a, b = np.diff(W12), np.diff(W23)
    if idx is not None:
        a, b = a[list(idx)], b[list(idx)]
    A = np.vstack([np.column_stack([a, a, 0 * a, b]),
                   np.column_stack([0 * b, b, b, a])])
    obj = lambda x: float(np.sum((A @ x) ** 2))
    cons = [{"type": "eq", "fun": lambda x: x[0] + x[1] + x[2] - 1},
            {"type": "ineq", "fun": lambda x: x[0]},
            {"type": "ineq", "fun": lambda x: x[1]},
            {"type": "ineq", "fun": lambda x: x[2]},
            {"type": "ineq", "fun": lambda x: x[0] * x[2] - x[3] ** 2}]
    mejor = None
    for s in np.random.default_rng(semilla).dirichlet([1, 1, 1], n_inicios):
        r = minimize(obj, np.r_[s, 0.0], constraints=cons, method="SLSQP",
                     options={"ftol": 1e-14, "maxiter": 500})
        if r.success and (mejor is None or r.fun < mejor.fun):
            mejor = r
    S11, S22, S33, S13 = mejor.x
    return dict(S11=S11, S22=S22, S33=S33, S13=S13,
                rho13=S13 / np.sqrt(S11 * S33))
