"""Pruebas de la rama contrafactual del mandato de segundo piso.

Cuatro grupos, con propósitos distintos.

``test_primitivos_*``  fijan la restricción de cuatro a tres agentes y el cierre
                       del par CORFO--MiPyME, que es el supuesto agregado.
``test_identidad_*``   fijan que la fracción recuperada vale exactamente 100 por
                       ciento con tau = lambda_A = 0, que NO es un resultado sino
                       la identidad algebraica del capítulo 4, y que por eso la
                       métrica se reporta desagregada.
``test_topologia_*``   fijan que esta topología sí admite la capa de
                       acoplamiento, a diferencia del caso principal de cuatro.
``test_cifras_*``      fijan las cifras que el informe reporta.

Ejecutar desde code/caballero

    python -m pytest test_caballero_contrafactual.py -v
"""

import numpy as np
import pytest

import caballero_caso_chileno as cc
import caballero_contrafactual_mandato as cm


RW, RM, RS = np.mean(cc.R_W), np.mean(cc.R_M), np.mean(cc.R_S)
G = (RS - RW) / 2


@pytest.fixture
def M():
    return cm.construir_M3(RW, RS, G)


@pytest.fixture
def sigmas():
    return cm.sigmas3()


# ======================================================= primitivos y cierre

def test_primitivos_restriccion_elimina_al_banco(M):
    """La construcción de tres sale de la de cuatro sin el banco."""
    M4 = cc.construir_M(RW, RS, r_m=0.0, g_mipyme=G, m_banco=0.0)
    for a in range(3):
        for b in range(3):
            if (a, b) in ((cm.CORFO, cm.MIPYME), (cm.MIPYME, cm.CORFO)):
                continue           # esas dos las completa el cierre
            assert M[a, b] == pytest.approx(M4[cm.IDX[a], cm.IDX[b]])


def test_primitivos_el_par_del_mandato_queda_vacio_al_restringir():
    """Sin cierre el par que el contrafactual habilita no tiene creencias.

    Es el supuesto que hubo que agregar, y la razón por la que la corrida se
    detuvo a consultarlo antes de elegir.
    """
    M4 = cc.construir_M(RW, RS, r_m=0.0, g_mipyme=G, m_banco=0.0)
    M3_crudo = M4[np.ix_(cm.IDX, cm.IDX)]
    assert M3_crudo[cm.CORFO, cm.MIPYME] == 0.0
    assert M3_crudo[cm.MIPYME, cm.CORFO] == 0.0
    assert M3_crudo[cm.CORFO, cm.MIPYME] + M3_crudo[cm.MIPYME, cm.CORFO] == 0.0


def test_primitivos_cierre_mayorista_da_excedente_positivo(M):
    """Con el cierre adoptado el par sí tiene ganancia de intercambio."""
    assert M[cm.CORFO, cm.MIPYME] == pytest.approx(RW)
    assert M[cm.MIPYME, cm.CORFO] == pytest.approx(G + (RS - RW))
    assert M[cm.CORFO, cm.MIPYME] + M[cm.MIPYME, cm.CORFO] > 0


def test_primitivos_el_cierre_casi_no_mueve_la_fraccion(sigmas):
    """Los dos cierres difieren en el nivel pero no en el cociente.

    Es lo que permitió acotar el riesgo del supuesto agregado: la fracción
    recuperada es un cociente donde el nivel de las tasas se cancela.
    """
    Ma = cm.construir_M3(RW, RS, G, cierre="mayorista")
    Mb = cm.construir_M3(RW, RS, G, cierre="subsidiada")
    for S in sigmas.values():
        fa = cm.fraccion_recuperada(S, Ma, cc.LAMBDA_A_PROPUESTO)["fraccion"]
        fb = cm.fraccion_recuperada(S, Mb, cc.LAMBDA_A_PROPUESTO)["fraccion"]
        assert abs(fa - fb) < 0.01


def test_primitivos_cierre_desconocido_se_rechaza():
    with pytest.raises(ValueError, match="cierre desconocido"):
        cm.construir_M3(RW, RS, G, cierre="inventado")


# ================================================ la identidad del capítulo 4

def test_identidad_cien_por_ciento_sin_friccion_ni_transparencia(M, sigmas):
    """Con tau = lambda_A = 0 la fracción es exactamente 100 por ciento.

    NO es un resultado. Bajo riesgo combinado con portafolio total fijo el
    bienestar depende sólo de w*, que no cambia entre escenarios, de modo que
    la recuperación completa es la identidad que el capítulo 4 documenta. Esta
    prueba existe para que el capítulo no la cite como hallazgo.
    """
    for S in sigmas.values():
        r = cm.fraccion_recuperada(S, M, lambda_A=0.0, tau=0.0)
        assert r["fraccion"] == pytest.approx(1.0, abs=1e-6)


def test_identidad_es_independiente_de_los_pares_habilitados(M, sigmas):
    """La identidad vale cualquiera sea el conjunto de pares de la red A.

    Es la razón por la que el bienestar recuperado NO es atribuible por par, y
    por la que la descomposición reparte el déficit y no la recuperación.
    """
    S = sigmas["equicorrelada"]
    base = cm.fraccion_recuperada(S, M, 0.0, 0.0)["fraccion"]
    Sigma_otra = cm.sigmas3(sigma_corfo_mipyme=0.6)["equicorrelada"]
    otra = cm.fraccion_recuperada(Sigma_otra, M, 0.0, 0.0)["fraccion"]
    assert base == pytest.approx(otra, abs=1e-6) == pytest.approx(1.0, abs=1e-6)


def test_identidad_tau_positivo_rompe_la_interpretacion(M, sigmas):
    """Con tau > 0 la fracción supera 100 por ciento y deja de ser una fracción.

    La referencia sin restricción no contiene tau, de modo que el cociente
    mezcla deshacer la restricción con agregar un beneficio que la referencia
    nunca tuvo. Por eso el informe reporta el efecto de tau sobre el volumen.
    """
    for S in sigmas.values():
        r = cm.fraccion_recuperada(S, M, cc.LAMBDA_A_PROPUESTO, tau=0.20)
        assert r["fraccion"] > 1.0


def test_identidad_el_deficit_se_descompone_de_forma_exacta(M, sigmas):
    """La suma del déficit por par reproduce el déficit total.

    Es lo que hace legítima la descomposición de la entrega 3: la desviación
    respecto de la referencia es una suma sobre coordenadas, es decir pares.
    """
    S = sigmas["equicorrelada"]
    lam = cc.LAMBDA_A_PROPUESTO
    r = cm.fraccion_recuperada(S, M, lam, 0.0)
    d = cm.descomponer_por_par(r["W_A"], r["brecha"], lam, 0.0)
    assert sum(d["share_deficit"].values()) == pytest.approx(1.0)
    assert d["deficit_total"] == pytest.approx(r["fraccion"] - 1.0, rel=1e-3)


# ========================================================= topología

def test_topologia_la_red_alternativa_si_reconecta_el_par_del_mandato():
    """A diferencia del caso principal, aquí la capa de acoplamiento aplica.

    Con Psi^A = I el par que la restricción separa vuelve a estar disponible,
    que es el mecanismo de recuperación de la fuente. En el caso chileno de
    cuatro agentes ese par NO se restaura, según fija
    ``caballero_caso_chileno.diagnostico_topologia``.
    """
    assert cm.PAR_MANDATO in cm.PARES
    d4 = cc.diagnostico_topologia()
    assert d4["arista_bloqueada_se_restaura"] is False


def test_topologia_el_par_del_mandato_carga_el_volumen(M, sigmas):
    """El par que el mandato prohíbe concentra el movimiento hacia la red A."""
    for S in sigmas.values():
        r = cm.fraccion_recuperada(S, M, cc.LAMBDA_A_PROPUESTO, 0.0)
        d = cm.descomponer_por_par(r["W_A"], r["brecha"], cc.LAMBDA_A_PROPUESTO, 0.0)
        clave = f"({cm.CORFO},{cm.MIPYME}) CORFO-MiPyME"
        assert d["share_volumen"][clave] > 0.60
        assert d["share_volumen"][clave] == max(d["share_volumen"].values())


# ============================================================ cifras del informe

def test_cifras_costo_del_mandato(M, sigmas):
    """El costo del mandato en los valores centrales de cada intervalo."""
    esperado = {"identidad": 0.5000, "equicorrelada": 0.4482, "por ciclo": 0.5141}
    for nom, S in sigmas.items():
        c = cm.costo_del_mandato(S, M)
        assert c["brecha_relativa"] == pytest.approx(esperado[nom], abs=2e-3)


def test_cifras_fraccion_recuperada_al_lambda_propuesto(M, sigmas):
    """Punto central de los intervalos, que es lo que alimenta la figura."""
    esperado = {"identidad": 0.7346, "equicorrelada": 0.7011,
                "por ciclo": 0.7151}  # lambda_A = 0,2655, reparto con riesgo combinado
    for nom, S in sigmas.items():
        r = cm.fraccion_recuperada(S, M, cc.LAMBDA_A_PROPUESTO, 0.0)
        assert r["fraccion"] == pytest.approx(esperado[nom], abs=2e-3)


def test_cifras_cuartiles_de_la_fraccion_sobre_la_rejilla(sigmas):
    """Fija los CUARTILES, no sólo la mediana, de la tabla de la Sección 4.1.

    La versión anterior fijaba sólo la mediana, de modo que pasaba con los
    cuartiles mal transcritos en el informe: el límite superior publicado para
    la matriz equicorrelada era el verdadero de la de ciclo, un corrimiento de
    fila al copiar. Fijarlos aquí impide que vuelva a ocurrir.

    Se recorre la misma rejilla que la corrida pero sólo en las dimensiones que
    la tabla agrega, es decir con lambda_A y tau fijos, de manera que son 4
    combinaciones por matriz (8 hasta el 18-dic-2026, cuando r_w pasó a ser
    sólo la tasa de crédito) y no hace falta regenerar el barrido completo.

    El IQR pasó a ser de cinco diezmilésimas, cuando antes era de unos tres
    puntos. No es un error de este test sino la consecuencia del cambio de
    parámetros, y el test que sigue lo fija como propiedad: al eliminar
    ``v_corfo`` la rejilla dejó de contener la única dimensión que rompía la
    estructura contable del programa, de modo que la cifra pasó a depender sólo
    de $\\Sigma$ y de la topología. Ver ``test_el_costo_no_depende_de_las_tasas``.
    """
    esperado = {"identidad": (0.7346, 0.7346, 0.7346),  # lambda_A = 0,2655
                "equicorrelada": (0.7012, 0.7013, 0.7013),
                "por ciclo": (0.7151, 0.7151, 0.7151)}
    for nom, S in sigmas.items():
        fracs = []
        for r_w in cm.REJILLA["r_w"]:
            for r_s in cm.REJILLA["r_s"]:
                if cc.margen_ifnb(r_s, r_w) <= 0:
                    continue
                for g in [0.0, cc.margen_ifnb(r_s, r_w)]:
                    Mx = cm.construir_M3(r_w, r_s, g)
                    fracs.append(cm.fraccion_recuperada(
                        S, Mx, cc.LAMBDA_A_PROPUESTO, 0.0)["fraccion"])
        assert len(fracs) == 4, f"{nom}: se esperaban 4 combinaciones admisibles"
        q1, med, q3 = np.percentile(fracs, [25, 50, 75])
        e1, emed, e3 = esperado[nom]
        assert q1 == pytest.approx(e1, abs=1e-3)
        assert med == pytest.approx(emed, abs=1e-3)
        assert q3 == pytest.approx(e3, abs=1e-3)
        assert (q3 - q1) < 0.001, f"{nom}: el IQR dejó de ser despreciable"


def test_el_costo_no_depende_de_las_tasas(sigmas):
    """El costo relativo del mandato es invariante a r_w, r_s y g_mipyme.

    Es un resultado del trabajo y no una casualidad de la rejilla, por lo tanto
    conviene fijarlo. Se recorre un rectángulo mucho más ancho que el declarado,
    con r_w entre 0,1 y 30 por ciento, r_s entre 4,2 y 95 por ciento y la
    ganancia de la MiPyME entre cero y 3, y el costo se mueve menos de un cuarto
    de punto.

    No es una propiedad general del modelo. Con una matriz de creencias
    arbitraria el mismo cociente recorre de 0,4 a 66 por ciento, según verifica
    el test que sigue. Lo que la hace invariante es la estructura contable que
    ``construir_M3`` impone, a saber que el ingreso de CORFO y el costo del IFNB
    se cancelan y que la ganancia de la MiPyME en el crédito directo excede a la
    del crédito del programa exactamente en el margen de intermediación.
    """
    for nom, S in sigmas.items():
        vistos = []
        for r_w in (0.001, 0.0423, 0.0473, 0.30):
            for r_s in (0.0423, 0.186757, 0.3163, 0.95):
                if r_s < r_w:
                    continue
                for g in (0.0, 0.5 * (r_s - r_w), r_s - r_w, 3.0):
                    vistos.append(cm.costo_del_mandato(
                        S, cm.construir_M3(r_w, r_s, g))["brecha_relativa"])
        assert max(vistos) - min(vistos) < 2.5e-3, (
            f"{nom}: el costo se movió {100*(max(vistos)-min(vistos)):.3f} puntos")


def test_el_costo_si_depende_de_la_matriz_de_creencias(sigmas):
    """Contraparte del anterior: la invariancia es de la estructura, no del modelo."""
    rng = np.random.default_rng(0)
    vistos = []
    for _ in range(6):
        Mx = rng.normal(0.0, 1.0, (3, 3))
        np.fill_diagonal(Mx, 0.0)
        vistos.append(cm.costo_del_mandato(
            sigmas["equicorrelada"], Mx)["brecha_relativa"])
    assert max(vistos) - min(vistos) > 0.5


def test_cifras_friccion_de_equilibrio(M, sigmas):
    """Fija las DOS fricciones de equilibrio, que no son una sola.

    El informe las reportaba como un único valor aproximado de 0,79, que es sólo
    el de la matriz equicorrelada.
    """
    esperado = {"identidad": 1.0005, "equicorrelada": 0.8883, "por ciclo": 0.9319}
    for nom, S in sigmas.items():
        lam = cm.friccion_de_equilibrio(S, M)
        assert lam == pytest.approx(esperado[nom], abs=1e-3)
        assert cm.fraccion_recuperada(S, M, lam - 0.05, 0.0)["fraccion"] > 0
        assert cm.fraccion_recuperada(S, M, lam + 0.05, 0.0)["fraccion"] < 0
        # El barrido de la corrida sólo la encierra entre estos dos nodos.
        assert 0.5 < lam < 1.1


def test_cifras_mayor_covarianza_cuesta_mas_y_recupera_menos(M):
    """Las dos monotonías que sostienen los paneles (b) y (c) del informe."""
    valores = [-0.30, 0.0, 0.30, 0.60]
    for nom in ("equicorrelada", "por ciclo"):
        costos, fracs = [], []
        for v in valores:
            S = cm.sigmas3(sigma_corfo_mipyme=v)[nom]
            assert cc.es_definida_positiva(S)
            r = cm.fraccion_recuperada(S, M, cc.LAMBDA_A_PROPUESTO, 0.0)
            costos.append(r["brecha_relativa"]); fracs.append(r["fraccion"])
        assert costos == sorted(costos), f"{nom}: el costo no es monótono creciente"
        assert fracs[-1] < fracs[0], f"{nom}: la fracción no decae"


def test_cifras_lambda_por_tramo(M, sigmas):
    """Tabla tab:lambda-tramo del capítulo 4, en el punto central.

    Micro es el tramo de mayor fricción y su rango coincide con LAMBDA_A_RANGO.
    El tramo Grande se retiró el 13-dic-2026. En todos los tramos la
    recuperación es positiva y mayor que en Micro, puesto que la fricción de
    cada otro tramo es menor.
    """
    assert cc.LAMBDA_A_POR_TRAMO["Micro"] == cc.LAMBDA_A_RANGO
    assert set(cc.LAMBDA_A_POR_TRAMO) == {"Micro", "Pequeña", "Mediana"}
    esperado = {  # (identidad, equicorrelada, por ciclo) en la cota inferior y la superior
        "Micro":   ((0.8721, 0.8559, 0.8626), (0.5972, 0.5463, 0.5675)),
        "Pequeña": ((0.9580, 0.9527, 0.9549), (0.7341, 0.7005, 0.7146)),
        "Mediana": ((0.9870, 0.9854, 0.9860), (0.8781, 0.8627, 0.8691)),
    }
    nombres = ("identidad", "equicorrelada", "por ciclo")
    for tramo, cotas in cc.LAMBDA_A_POR_TRAMO.items():
        for lam, esp in zip(cotas, esperado[tramo]):
            for k, (nom, e) in enumerate(zip(nombres, esp)):
                f = cm.fraccion_recuperada(sigmas[nom], M, lam, 0.0)["fraccion"]
                assert f == pytest.approx(e, abs=2e-3)
                assert f >= esperado["Micro"][1][k] - 2e-3


def test_caso_base_es_la_identidad():
    """Decisión del autor del 13-dic-2026, ver ``sigma_identidad``."""
    assert cm.SIGMA_BASE == "identidad"
    assert list(cm.sigmas3())[0] == "identidad"
    np.testing.assert_array_equal(cm.sigmas3()["identidad"], np.eye(3))


def test_umbrales_de_la_identidad_son_simetricos(M):
    """Con la identidad la banda de Sigma13 con recuperación positiva es
    simétrica, y sus bordes son los de tab:umbral-sigma."""
    for lam, u in ((cc.LAMBDA_A_RANGO[0], 0.934), (cc.LAMBDA_A_PROPUESTO, 0.857),
                   (cc.LAMBDA_A_RANGO[1], 0.773)):
        d = cm.umbrales_de_signo("identidad", M, lam, n_nodos=80)
        assert d["superior"] == pytest.approx(u, abs=2e-3)
        assert d["inferior"] == pytest.approx(-u, abs=2e-3)


def test_umbral_inferior_de_las_variantes(M):
    """El lado negativo, que el barrido desde -0,45 no mostraba."""
    esperado = {"equicorrelada": (-0.696, 0.857), "por ciclo": (-0.846, 0.721)}
    for nom, (lo, hi) in esperado.items():
        d = cm.umbrales_de_signo(nom, M, cc.LAMBDA_A_PROPUESTO, n_nodos=80)
        assert d["inferior"] == pytest.approx(lo, abs=2e-3)
        assert d["superior"] == pytest.approx(hi, abs=2e-3)
        assert cm.umbral_de_signo(nom, M, cc.LAMBDA_A_PROPUESTO, 80) == pytest.approx(hi, abs=2e-3)


def test_sensibilidad_de_la_identidad(M):
    """Esquina más exigente de la sensibilidad a Sigma12 y Sigma23."""
    d = cm.sensibilidad_identidad(M, cc.LAMBDA_A_PROPUESTO, s12=-0.3, s23=-0.31)
    assert d["fraccion"] == pytest.approx(0.7195, abs=2e-3)
    assert d["umbral_inferior"] == pytest.approx(-0.690, abs=3e-3)
    assert d["umbral_superior"] == pytest.approx(0.857, abs=3e-3)


def test_escala_de_sigma_mueve_la_recuperacion_pero_no_el_costo(M):
    """Observación C2. La escala de Sigma es una convención: con la identidad
    (traza 3) y con traza uno el costo del mandato es el mismo, pero la fracción
    recuperada no, porque depende de lambda_A relativa a la varianza. Con la
    identidad y riesgo combinado vale exactamente 1 - lambda_A / sigma^2."""
    I3 = cm.sigma_identidad()
    for lam, (e_id, e_t1) in ((0.128, (0.8721, 0.6162)),
                              (cc.LAMBDA_A_PROPUESTO, (0.7346, 0.2035)),
                              (0.403, (0.5972, -0.2084))):
        a = cm.fraccion_recuperada(I3, M, lam, 0.0)
        b = cm.fraccion_recuperada(I3 / 3.0, M, lam, 0.0)
        assert a["brecha_relativa"] == pytest.approx(b["brecha_relativa"], abs=1e-3)
        assert a["fraccion"] == pytest.approx(e_id, abs=2e-3)
        assert b["fraccion"] == pytest.approx(e_t1, abs=2e-3)
        assert a["fraccion"] == pytest.approx(1 - lam, abs=2e-3)
        assert b["fraccion"] == pytest.approx(1 - 3 * lam, abs=2e-3)


def test_orden_entre_tramos_no_depende_de_la_escala(M):
    """Lo robusto a la escala: Mediana > Pequeña > Micro en cada cota."""
    for S in (cm.sigma_identidad(), cm.sigma_identidad() / 3.0):
        for k in range(2):
            f = {t: cm.fraccion_recuperada(S, M, cc.LAMBDA_A_POR_TRAMO[t][k], 0.0)["fraccion"]
                 for t in ("Micro", "Pequeña", "Mediana")}
            assert f["Mediana"] > f["Pequeña"] > f["Micro"]


def test_costo_con_identidad_es_la_forma_cerrada():
    """Observación C1. Con Sigma = sigma^2 I el punto estable se separa por arista,
    W_ij = s_ij / (4 gamma sigma^2), y el costo es s13^2 / (s12^2 + s13^2 + s23^2).
    El cierre fija s12 = 0 y s13 = s23 = g + r_s, de modo que vale 1/2."""
    for r_w, r_s, g in ((0.0423, 0.1836, 0.0), (0.0473, 0.2834, 0.1), (0.01, 0.5, 2.0)):
        Mx = cm.construir_M3(r_w, r_s, g)
        s = Mx + Mx.T
        assert s[cm.CORFO, cm.IFNB] == pytest.approx(0.0)
        assert s[cm.CORFO, cm.MIPYME] == pytest.approx(s[cm.IFNB, cm.MIPYME])
        for S in (cm.sigma_identidad(), cm.sigma_identidad() / 3.0):
            c = cm.costo_del_mandato(S, Mx)
            sig2 = S[0, 0]
            assert c["W_ref"][cm.CORFO, cm.MIPYME] == pytest.approx(
                s[cm.CORFO, cm.MIPYME] / (4 * sig2), rel=2e-3)
            assert c["brecha_relativa"] == pytest.approx(0.5, abs=1e-3)
