"""Corrida de la rama contrafactual del mandato de segundo piso.

CORRIDA BAJO SUPUESTOS DECLARADOS. No es la calibración del objetivo
específico 3. Los supuestos agregados y quién los decidió están en el
encabezado de ``caballero_contrafactual_mandato``.

Ejecutar desde la raíz del repositorio, sin variables de entorno

    python code/caballero/caballero_corrida_contrafactual.py

Produce ``caballero_contrafactual_resultados.csv`` en el directorio desde el
que se ejecuta. **No produce la figura**: los cuatro paneles de
``caballero_contrafactual_sensibilidad.png`` se construyeron fuera de este
script y por lo tanto no son reproducibles desde el repositorio, igual que las
demás figuras del documento. Las cifras que la figura muestra sí salen del CSV,
salvo las fricciones de equilibrio de las tres matrices, que vienen de
``caballero_contrafactual_mandato.friccion_de_equilibrio``.

Versionar este archivo no compromete al autor con sus cifras. Siguen abiertas la
decisión sobre la restricción de balance y el costo de originación minorista de
CORFO que el cierre adoptado fija en cero; si cualquiera de las dos cambia, hay
que rehacer esta corrida. Lo que el versionado hace es volver auditable lo que el
documento ya afirma, no declararlo definitivo.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import caballero_caso_chileno as cc  # noqa: E402
import caballero_contrafactual_mandato as cm  # noqa: E402


def bloque(t):
    print("\n" + "=" * 76 + f"\n{t}\n" + "=" * 76)




def main():
    filas = []
    SIG = cm.sigmas3()

    # ====================================================== 0. la rejilla
    bloque("0. Rejilla tras eliminar al banco")
    n_comb = (len(cm.REJILLA["r_w"]) * len(cm.REJILLA["r_s"]) *
              2 *                                   # g_mipyme: 0 y r_s - r_w
              len(cm.REJILLA["lambda_A"]) * len(cm.REJILLA["tau"]) * len(SIG))
    print(f"  La rejilla recorre {n_comb} combinaciones, que son las que el documento")
    print("  defiende. Quedó en ese tamaño al eliminar v_corfo, fijar tau en cero y")
    print("  recorrer lambda_A dentro de su rango declarado; r_m salió de los")
    print("  primitivos al no estar el Banco en esta red. Ver el comentario de")
    print("  REJILLA en el módulo para la razón de cada uno.")

    # ============================================ 1a. costo del mandato
    bloque("1a. Costo del mandato de segundo piso (entrega 1, primera parte)")
    print("  Brecha entre el bienestar sin restricción y el de la red Tradicional")
    print("  sola con el par CORFO--MiPyME prohibido. No interviene la capa dual ni")
    print("  ningún parámetro no observable, de modo que es la cifra más robusta.")
    print(f"\n  {'Sigma':16s} {'U_ref':>9s} {'U_T':>9s} {'brecha':>9s} {'% de U_ref':>11s}")
    for nom, S in SIG.items():
        c = cm.costo_del_mandato(S, _M_central())
        print(f"  {nom:16s} {c['U_ref']:9.5f} {c['U_T']:9.5f} {c['brecha']:9.5f} "
              f"{100*c['brecha_relativa']:10.1f}%")

    # ======================================= 1b/4. fracción recuperada y tau
    bloque("1b. Fracción del costo que recupera la red Alternativa, con tau = 0")
    print(f"  Barrido de lambda_A sobre el intervalo declarado {cm.INTERVALO_LAMBDA},")
    print(f"  el mismo del caso principal.")
    print(f"\n  {'lambda_A':>9s} " + " ".join(f"{n:>16s}" for n in SIG))
    for lam in [0.0, 0.1, cc.LAMBDA_A_PROPUESTO, 0.5, 1.0, 2.0, 5.0]:
        cel = []
        for nom, S in SIG.items():
            r = cm.fraccion_recuperada(S, _M_central(), lam, 0.0)
            filas.append(dict(bloque="lambda_A", sigma=nom, **_plano(r)))
            cel.append(f"{100*r['fraccion']:15.1f}%")
        marca = "   <- propuesto" if abs(lam - cc.LAMBDA_A_PROPUESTO) < 1e-9 else ""
        print(f"  {lam:9.3f} " + " ".join(cel) + marca)
    print("\n  En lambda_A = 0 da exactamente 100 %, y eso NO es un resultado: es la")
    print("  identidad algebraica del capítulo 4, dado que con portafolio total fijo")
    print("  el bienestar bajo riesgo combinado depende sólo de w*, que no cambia.")

    # Barrido fino para la figura. Los siete nodos de arriba bastan para la
    # tabla, pero una curva dibujada sobre ellos tendría quiebres donde el
    # modelo es suave. Se recorre hasta pasada la fricción de equilibrio, que
    # es donde la curva cruza cero, y se marcan los dos extremos del intervalo
    # declarado para que la figura pueda sombrearlo sin coordenadas a mano.
    finos = sorted({0.0, 0.05, 0.1, cc.LAMBDA_A_RANGO[0], 0.15, 0.2,
                    cc.LAMBDA_A_PROPUESTO, 0.3, 0.35, cc.LAMBDA_A_RANGO[1],
                    0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0})
    for lam in finos:
        for nom, S in SIG.items():
            r = cm.fraccion_recuperada(S, _M_central(), lam, 0.0)
            filas.append(dict(bloque="lambda_A_fino", sigma=nom, **_plano(r)))
    print(f"\n  Barrido fino para la figura: {len(finos)} nodos por matriz, "
          f"de {finos[0]:.2f} a {finos[-1]:.2f}.")

    bloque("4. Efecto de tau, reportado sobre el volumen de la red Alternativa")
    print(f"  Intervalo declarado {cm.INTERVALO_TAU}, el mismo del caso principal.")
    print("  Se reporta el volumen y no la fracción recuperada, porque la referencia")
    print("  sin restricción no contiene tau y el cociente dejaría de ser")
    print("  interpretable, según se documenta en el encabezado del módulo.")
    print(f"\n  {'tau':>7s} " + " ".join(f"{n:>26s}" for n in SIG))
    print(f"  {'':7s} " + " ".join(f"{'vol A':>12s} {'frac (no usar)':>13s}" for _ in SIG))
    for tau in [0.0, 0.01, 0.025, 0.05, 0.10, 0.20]:
        cel = []
        for nom, S in SIG.items():
            r = cm.fraccion_recuperada(S, _M_central(), cc.LAMBDA_A_PROPUESTO, tau)
            vol = sum(abs(r["W_A"][a, b]) for a, b in cm.PARES)
            filas.append(dict(bloque="tau", sigma=nom, volumen_A=float(vol), **_plano(r)))
            cel.append(f"{vol:12.5f} {100*r['fraccion']:12.0f}%")
        print(f"  {tau:7.3f} " + " ".join(cel))

    # ================================ 1c. lambda_A por tramo de tamaño (T-24)
    bloque("1c. Fracción recuperada en las tres cotas de lambda_A de cada tramo")
    print("  Micro, Pequeña y Mediana se evalúan por separado, cada una con sus")
    print("  cotas del boletín TIC de la ELE-5 y su punto medio. El tramo Grande")
    print("  se retiró por no ser población del programa. r_s no se mueve por")
    print("  tramo y, por la invariancia a las tasas, la fracción depende sólo de")
    print("  lambda_A y de Sigma. Se reporta la mediana sobre las combinaciones de")
    print("  tasas, cuyo recorrido no supera 0,1 puntos, junto con los dos umbrales")
    print("  de Sigma[CORFO,MiPyME] en que la fracción cambia de signo.")
    print(f"\n  {'tramo':9s} {'cota':8s} {'lambda_A':>9s} " +
          " ".join(f"{n+' med%':>18s} {'umbrales':>16s}" for n in SIG))
    for tramo, (lo_, hi_) in cc.LAMBDA_A_POR_TRAMO.items():
        for cota, lam in (("inf", lo_), ("central", (lo_ + hi_) / 2), ("sup", hi_)):
            cel = []
            for nom, S in SIG.items():
                r = cm.fraccion_recuperada(S, _M_central(), lam, 0.0)
                med = float(np.median([
                    cm.fraccion_recuperada(S, cm.construir_M3(a, b, g), lam, 0.0)["fraccion"]
                    for a in cm.REJILLA["r_w"] for b in cm.REJILLA["r_s"]
                    for g in (0.0, cc.margen_ifnb(b, a))]))
                u = cm.umbrales_de_signo(nom, _M_central(), lam)
                filas.append(dict(bloque="lambda_A_tramo", sigma=nom, tramo=tramo,
                                  cota=cota, umbral_sigma_cm=u["superior"],
                                  umbral_sigma_cm_inferior=u["inferior"],
                                  fraccion_mediana_rejilla=med, **_plano(r)))
                txt = " ".join("n.c." if x is None else f"{x:+.3f}"
                               for x in (u["inferior"], u["superior"]))
                cel.append(f"{100*med:17.1f}% {txt:>16s}")
            print(f"  {tramo:9s} {cota:8s} {lam:9.4f} " + " ".join(cel))

    # ======================== 1d. la misma tabla con las dos normalizaciones
    bloque("1d. Fracción recuperada por tramo con las dos escalas de Sigma")
    print("  La escala de Sigma es una convención que los datos no fijan. El caso")
    print("  base usa la identidad (varianzas unitarias, traza 3), la convención de")
    print("  Venegas; el estimador de Jalan normaliza la traza a uno. El costo del")
    print("  mandato no depende de la escala, pero la fracción recuperada sí, ya")
    print("  que compara la fricción con el riesgo: lo que importa es lambda_A")
    print("  relativa a la varianza. Se reporta con las dos escalas, en el punto")
    print("  central de las tasas, para la identidad y su versión de traza uno.")
    ESCALAS = {"identidad (traza 3)": cm.sigma_identidad(),
               "traza 1": cm.sigma_identidad() / 3.0}
    print(f"\n  {'tramo':9s} {'cota':8s} {'lambda_A':>9s} " +
          " ".join(f"{n:>22s}" for n in ESCALAS) + f" {'costo id/t1':>14s}")
    for tramo, (lo_, hi_) in cc.LAMBDA_A_POR_TRAMO.items():
        for cota, lam in (("inf", lo_), ("central", (lo_ + hi_) / 2), ("sup", hi_)):
            cel, costos = [], []
            for nom, S in ESCALAS.items():
                r = cm.fraccion_recuperada(S, _M_central(), lam, 0.0)
                sigma2 = float(np.trace(S)) / S.shape[0]
                filas.append(dict(bloque="normalizacion", sigma=nom, tramo=tramo,
                                  cota=cota, friccion_relativa=lam / sigma2,
                                  **_plano(r)))
                cel.append(f"{100*r['fraccion']:21.1f}%")
                costos.append(f"{100*r['brecha_relativa']:.1f}")
            print(f"  {tramo:9s} {cota:8s} {lam:9.4f} " + " ".join(cel) +
                  f" {'/'.join(costos):>14s}")
    print("\n  Con cualquier escala la fracción cae con la fricción y el orden entre")
    print("  tramos se mantiene (Mediana > Pequeña > Micro); el nivel no.")

    # ======================================= 2. barrido de Sigma[CORFO,MiPyME]
    bloque("2. Variación con Sigma[CORFO,MiPyME] (entrega 2)")
    print("  Es la entrada del contrato prohibido. Se recorre cada variante por")
    print("  separado dentro del tramo en que es definida positiva, puesto que las")
    print("  tres no admiten el mismo tramo.")
    print(f"  Rango recorrido {cm.RANGO_SIGMA_CM}.")
    nodos = np.round(np.arange(-0.90, 0.9001, 0.15), 2)
    print(f"\n  {'Sigma_CM':>9s} " +
          " ".join(f"{n+' brecha%':>18s} {n+' frac%':>16s}" for n in SIG))
    for v in nodos:
        S3 = cm.sigmas3(sigma_corfo_mipyme=v)
        cel = []
        for nom, S in S3.items():
            if not cc.es_definida_positiva(S):
                cel.append(f"{'no def. pos.':>18s} {'':>16s}")
                continue
            r = cm.fraccion_recuperada(S, _M_central(), cc.LAMBDA_A_PROPUESTO, 0.0)
            filas.append(dict(bloque="sigma_corfo_mipyme", sigma=nom,
                              sigma_cm=float(v), **_plano(r)))
            cel.append(f"{100*r['brecha_relativa']:17.1f}% {100*r['fraccion']:15.1f}%")
        print(f"  {v:9.2f} " + " ".join(cel))
    for nom in SIG:
        print(f"  {nom:14s} definida positiva entre "
              f"{cm.sigma_minima_definida_positiva(nom):+.3f} y "
              f"{cm.sigma_maxima_definida_positiva(nom):+.3f}")

    # ==================================== 2b. umbrales en las tres fricciones
    bloque("2b. Umbrales de Sigma[CORFO,MiPyME] en las tres fricciones del Micro")
    print(f"\n  {'Sigma':16s} " + " ".join(f"{'lambda '+format(l, '.4f'):>22s}"
                                         for l in cm.REJILLA['lambda_A']))
    for nom in SIG:
        cel = []
        for lam in cm.REJILLA["lambda_A"]:
            u = cm.umbrales_de_signo(nom, _M_central(), lam)
            filas.append(dict(bloque="umbrales_sigma", sigma=nom, lambda_A=lam,
                              umbral_inferior=u["inferior"],
                              umbral_superior=u["superior"]))
            cel.append(" ".join("n.c." if x is None else f"{x:+.3f}"
                                for x in (u["inferior"], u["superior"])))
        print(f"  {nom:16s} " + " ".join(f"{c:>22s}" for c in cel))

    # ================================ 2c. sensibilidad del caso base
    bloque("2c. Sensibilidad de la identidad a Sigma12 y Sigma23, lambda central")
    print("  Sigma23 recorre el margen de error de la medición con la CMF, de")
    print("  -0,31 a 0,29; Sigma12 se mueve en +-0,3 porque ningún dato fija su")
    print("  signo. Se reportan también las cuatro esquinas combinadas.")
    casos = [(0.0, 0.0), (0.0, -0.31), (0.0, 0.29), (-0.3, 0.0), (0.3, 0.0),
             (-0.3, -0.31), (-0.3, 0.29), (0.3, -0.31), (0.3, 0.29)]
    print(f"\n  {'Sigma12':>8s} {'Sigma23':>8s} {'costo%':>8s} {'frac%':>8s} "
          f"{'umbral inf':>11s} {'umbral sup':>11s}")
    for s12, s23 in casos:
        d = cm.sensibilidad_identidad(_M_central(), cc.LAMBDA_A_PROPUESTO, s12, s23)
        filas.append(dict(bloque="sensibilidad_identidad", sigma="identidad",
                          lambda_A=cc.LAMBDA_A_PROPUESTO, **d))
        print(f"  {s12:8.2f} {s23:8.2f} {100*d['costo']:7.1f}% {100*d['fraccion']:7.1f}% "
              f"{d['umbral_inferior']:11.3f} {d['umbral_superior']:11.3f}")

    # =========================================== 3. descomposición por par
    bloque("3. Descomposición por par (entrega 3)")
    print("  Con Psi^A = I la red Alternativa habilita los tres pares, no sólo el del")
    print("  mandato, de modo que el cambio no es atribuible sólo a que CORFO preste")
    print("  directo. Hay que separar dos cosas que no se descomponen igual.")
    print("\n  El VOLUMEN de la red Alternativa sí se reparte por par.")
    print("  El BIENESTAR RECUPERADO no es atribuible por par en esta contabilidad,")
    print("  porque con tau = lambda_A = 0 vale 100 % cualquiera sea el conjunto de")
    print("  pares habilitados: no proviene de ningún par sino del portafolio fijo.")
    print("  Lo que sí se descompone de forma exacta es el DÉFICIT respecto de ese")
    print("  100 %, que es lo que se reporta.")
    for nom, S in SIG.items():
        r = cm.fraccion_recuperada(S, _M_central(), cc.LAMBDA_A_PROPUESTO, 0.0)
        d = cm.descomponer_por_par(r["W_A"], r["brecha"], cc.LAMBDA_A_PROPUESTO, 0.0)
        print(f"\n  {nom} (fracción recuperada {100*r['fraccion']:.1f} %)")
        print(f"    {'coordenada':28s} {'W^A':>10s} {'% volumen':>10s} {'% déficit':>10s}")
        for k in d["deficit_fraccion"]:
            wa = d["volumen"].get(k)
            sv = d["share_volumen"].get(k)
            print(f"    {k:28s} "
                  f"{(f'{wa:+10.5f}' if wa is not None else f'{chr(8212):>10s}')} "
                  f"{(f'{100*sv:9.1f}%' if sv is not None else f'{chr(8212):>10s}')} "
                  f"{100*d['share_deficit'][k]:9.1f}%")
            filas.append(dict(bloque="descomposicion", sigma=nom, par=k,
                              W_A_par=wa, share_volumen=sv,
                              share_deficit=d["share_deficit"][k],
                              fraccion=r["fraccion"]))
        print(f"    {'suma':28s} {chr(8212):>10s} {100*sum(d['share_volumen'].values()):9.1f}% "
              f"{100*sum(d['share_deficit'].values()):9.1f}%")
        print("    La posición propia es la diagonal de W^A, que no es un contrato con")
        print("    nadie; se deja como fila aparte en vez de repartirla entre los pares.")

    # ============================================= 5. rango sobre la rejilla
    bloque("5. Rango sobre la rejilla, combinaciones admisibles (entrega 1 y 5)")
    adm = _rejilla(filas, SIG)
    return pd.DataFrame(filas), adm


def _M_central():
    """Punto central de la rejilla, que es el que ilustran las tablas y figuras.

    La ganancia de la MiPyME se fija en la mitad de su rango, es decir la mitad
    del margen de intermediación, por la misma razón que antes se fijaba en la
    mitad del subsidio: es el punto medio del único intervalo que el trabajo
    puede defender para una cantidad que ninguna fuente mide.
    """
    rw, rs = np.mean(cc.R_W), np.mean(cc.R_S)
    return cm.construir_M3(rw, rs, (rs - rw) / 2)


def _plano(r):
    """Aplana el resultado dejando fuera las matrices, para el CSV."""
    return {k: (float(v) if np.isscalar(v) else v)
            for k, v in r.items() if k not in ("W_A", "W_T_dual", "P_eff")}


def _rejilla(filas, SIG):
    reg = []
    for r_w in cm.REJILLA["r_w"]:
        for r_s in cm.REJILLA["r_s"]:
            margen = cc.margen_ifnb(r_s, r_w)
            for g in [0.0, margen]:
                for lam in cm.REJILLA["lambda_A"]:
                    for tau in cm.REJILLA["tau"]:
                        M = cm.construir_M3(r_w, r_s, g)
                        for nom, S in SIG.items():
                            try:
                                r = cm.fraccion_recuperada(S, M, lam, tau)
                            except Exception:
                                continue
                            reg.append(dict(
                                bloque="rejilla", sigma=nom, r_w=r_w,
                                r_s=r_s, g_mipyme=g,
                                margen_ifnb=margen, **_plano(r)))
    df = pd.DataFrame(reg)
    filas.extend(reg)

    adm = df[df["margen_ifnb"] > 0]
    print(f"  Combinaciones evaluadas .......................... {len(df)}")
    print(f"  Admisibles, margen del IFNB positivo ............. {len(adm)}")
    print("  El margen del IFNB es ahora positivo en toda la rejilla, puesto que")
    print("  r_s se mide directamente y supera a r_w por entre 13,6 y 24,1 puntos.")
    print("  La versión anterior descartaba la mitad de las combinaciones, que es")
    print("  lo que ocurría al derivar r_s de un descuento contra otro mercado.")

    sub = adm[adm["tau"] == 0.0]
    print(f"\n  Costo del mandato, como % del bienestar de referencia")
    print(f"  {'Sigma':16s} {'mediana':>9s} {'IQR':>17s} {'min-max':>17s}")
    for nom in SIG:
        v = 100 * adm[adm["sigma"] == nom]["brecha_relativa"]
        print(f"  {nom:16s} {v.median():8.1f}% {v.quantile(.25):7.1f}-{v.quantile(.75):<8.1f}% "
              f"{v.min():7.1f}-{v.max():<8.1f}%")

    print(f"\n  Fracción recuperada con tau = 0, DESAGREGADA por lambda_A")
    print("  No se agrupa sobre lambda_A porque la rejilla sólo tiene tres valores")
    print("  discretos y es el factor dominante, de modo que los cuartiles de la")
    print("  mezcla no serían interpretables.")
    print(f"\n  {'lambda_A':>9s} {'Sigma':16s} {'n':>4s} {'mediana':>9s} {'IQR':>17s} "
          f"{'min-max':>17s}")
    for lam in sorted(sub["lambda_A"].unique()):
        for nom in SIG:
            v = 100 * sub[(sub["sigma"] == nom) & (sub["lambda_A"] == lam)]["fraccion"]
            print(f"  {lam:9.3f} {nom:16s} {len(v):4d} {v.median():8.1f}% "
                  f"{v.quantile(.25):7.1f}-{v.quantile(.75):<8.1f}% "
                  f"{v.min():7.1f}-{v.max():<8.1f}%")
    return adm


if __name__ == "__main__":
    df, adm = main()
    df.to_csv("caballero_contrafactual_resultados.csv", index=False)
    print(f"\nEscrito caballero_contrafactual_resultados.csv con {len(df)} filas.")
