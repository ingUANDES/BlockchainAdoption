"""Pruebas de identificacion_rangos.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import identificacion_rangos as ir  # noqa: E402


def grafos_aleatorios(cantidad, semilla=20261221):
    generador = np.random.default_rng(semilla)
    for _ in range(cantidad):
        n = int(generador.integers(2, 8))
        p = generador.uniform(0.1, 0.9)
        p_lazo = generador.choice([0.0, 0.3, 1.0])
        aristas = [(i, j) for i, j in ir.pares_libres(n)
                   if generador.random() < (p_lazo if i == j else p)]
        yield n, aristas


def test_cadena_k23_y_par_directo():
    assert ir.rango_exacto(*ir.red_programa(1)) == 3
    assert ir.rango_exacto(*ir.bipartita_completa(2, 3)) == 8
    assert ir.rango_exacto(*ir.red_programa_con_par_directo(1)) == 6


def test_tabla_red_programa():
    obtenido = []
    for q in range(1, 7):
        sin = ir.red_programa(q)
        con = ir.red_programa_con_par_directo(q)
        for familia in (sin, con):
            assert ir.rango_exacto(*familia) == ir.rango_teorico(*familia)
        obtenido.append((ir.rango_exacto(*sin), ir.rango_exacto(*con)))
        assert sum(ir.deficit_teorico(*sin)) == 2 * q + 1
    assert obtenido == [(3, 6), (5, 10), (8, 15), (12, 21), (17, 28), (23, 36)]


def test_red_completa_46():
    n, aristas = ir.red_completa(46)
    assert ir.rango_teorico(n, aristas) == 1081
    assert ir.rango_muestral(n, aristas, 2, semilla=0) == 1081
    assert ir.rango_muestral(n, aristas, 1, semilla=0) == 1035


def test_rango_exacto_en_grafos_aleatorios():
    for n, aristas in grafos_aleatorios(300):
        if not aristas:
            assert ir.rango_teorico(n, aristas) == 0
        assert ir.rango_exacto(n, aristas) == ir.rango_teorico(n, aristas), (n, aristas)


def test_base_nucleo():
    for n, aristas in grafos_aleatorios(100):
        base = ir.base_nucleo(n, aristas)
        assert len(base) == sum(ir.deficit_teorico(n, aristas))
        if base:
            assert ir.rango(np.array([S.ravel() for S in base])) == len(base)
        for S in base:
            np.testing.assert_array_equal(S, S.T)
            for D in ir.diferencias_canonicas(n, aristas):
                assert not np.any(ir.aplica_L(S, D, aristas))


@pytest.mark.parametrize("x", range(1, 5))
@pytest.mark.parametrize("y", range(1, 5))
def test_bipartita_completa(x, y):
    n, aristas = ir.bipartita_completa(x, y)
    assert sum(ir.deficit_teorico(n, aristas)) == x * y + 1
    assert ir.rango_exacto(n, aristas) == x * (x + 1) // 2 + y * (y + 1) // 2 - 1


@pytest.mark.parametrize("x", range(1, 5))
@pytest.mark.parametrize("y", range(1, 5))
def test_cierre_con_pares_del_mismo_lado(x, y):
    n, aristas = ir.bipartita_completa(x, y)
    candidatos = [(i, k) for i in range(n) for k in range(i + 1, n)
                  if (i < x) == (k < x)]
    if not candidatos:
        pytest.skip("no hay pares del mismo lado")
    generador = np.random.default_rng([x, y])
    for _ in range(20):
        tamano = int(generador.integers(1, len(candidatos) + 1))
        elegidos = generador.choice(len(candidatos), size=tamano, replace=False)
        F = [candidatos[c] for c in elegidos]
        cubiertos = {v for par in F for v in par}
        X_F = sum(v < x for v in cubiertos)
        Y_F = len(cubiertos) - X_F
        esperado = (x - X_F) * (y - Y_F)
        ampliado = aristas + F
        assert sum(ir.deficit_teorico(n, ampliado)) == esperado, F
        assert n * (n + 1) // 2 - ir.rango_exacto(n, ampliado) == esperado, F


def test_numero_de_diferencias():
    casos = (
        ("estrella", ir.estrella, range(1, 6)),
        ("programa", ir.red_programa, range(1, 9)),
        ("completa_sin_lazos", ir.red_completa, range(3, 9)),
        ("completa_con_lazos",
         lambda n: ir.red_completa(n, lazos=True), range(2, 7)),
    )
    for familia, grafo, valores in casos:
        for v in valores:
            assert (ir.diferencias_hasta_rango_maximo(*grafo(v))
                    == ir.minimo_diferencias_teorico(familia, v)), (familia, v)


def test_par_explicito_red_completa_sin_lazos():
    for n in range(4, 11):
        _, aristas = ir.red_completa(n)
        par = ir.par_red_completa_sin_lazos(n)
        assert len(par) == 2
        for D in par:
            assert D.shape == (n, n)
            np.testing.assert_array_equal(D, np.round(D))
            np.testing.assert_array_equal(D, D.T)
            assert not np.any(np.diag(D))
        M = ir.matriz_informacion(n, aristas, par)
        assert ir.rango_racional(M) == n * (n + 1) // 2, n
    # El par del caso n >= 5 no alcanza el rango máximo en n = 4.
    _, aristas = ir.red_completa(4)
    D1 = np.ones((4, 4)) - np.eye(4)
    D2 = np.zeros((4, 4))
    D2[0, 1] = D2[1, 0] = D2[1, 2] = D2[2, 1] = 1.0
    assert ir.rango_racional(ir.matriz_informacion(4, aristas, [D1, D2])) == 9


def test_una_diferencia():
    for n in range(4, 9):
        assert ir.rango_muestral(*ir.red_completa(n), 1) == n * (n - 1) // 2
    for n in range(2, 7):
        _, aristas = ir.red_completa(n, lazos=True)
        M = ir.matriz_informacion(n, aristas, [np.eye(n)])
        assert ir.rango_racional(M) == n * (n + 1) // 2
        assert ir.rango_muestral(n, aristas, 1) == n * (n + 1) // 2


def test_triangulo():
    n, aristas = ir.red_completa(3)
    assert ir.rango_muestral(n, aristas, 2) == 5
    assert ir.rango_muestral(n, aristas, 3) == 6


def test_molino_y_estrella():
    for k in range(1, 5):
        n, aristas = ir.molino(k)
        assert ir.rango_exacto(n, aristas) == n * (n + 1) // 2
    for q in range(2, 6):
        n, aristas = ir.estrella(q)
        assert n * (n + 1) // 2 - ir.rango_exacto(n, aristas) == q + 1


@pytest.mark.parametrize("n", range(4, 8))
def test_comprobacion_simbolica(n):
    pytest.importorskip("sympy")
    resultado = ir.comprobacion_simbolica(n)
    comunes = {"solucion_unica_nula"}
    if n == 4:
        esperadas = comunes | {"entradas_D1_D2", "par_general_en_cuatro"}
    else:
        esperadas = comunes | {"identidad_D1", "parametrizacion_D1",
                               "dimension_nucleo_D1", "entradas_D2"}
    assert set(resultado) == esperadas
    for clave, valor in resultado.items():
        if clave == "dimension_nucleo_D1":
            assert valor == n
        else:
            assert valor is True, clave


@pytest.mark.parametrize("q", range(1, 11))
def test_diferencias_explicitas_programa(q):
    n, aristas = ir.red_programa(q)
    permitidas = ir._mascara(n, aristas)
    diferencias = ir.diferencias_explicitas_programa(q)
    assert len(diferencias) == max(2, (q + 1) // 2)
    for D in diferencias:
        assert D.shape == (n, n)
        assert np.issubdtype(D.dtype, np.integer)
        np.testing.assert_array_equal(D, D.T)
        assert not np.any(D[~permitidas])
    M = ir.matriz_informacion(n, aristas, diferencias)
    assert ir.rango_racional(M) == ir.rango_teorico(n, aristas)
    assert ir.rango_teorico(n, aristas) == q * (q + 1) // 2 + 2


def test_red_ocde(material):
    diferencias = ir.carga_diferencias_ocde(material)
    assert len(diferencias) == 49
    for D in diferencias:
        assert D.shape == (46, 46)
        np.testing.assert_allclose(D, D.T)
        assert not np.any(np.diag(D))
    r = ir.resumen_ocde(diferencias)
    assert r["rango"] == 1081
    assert r["razon_entradas_libres"] == pytest.approx(0.0016516, rel=1e-3)
    assert r["razon_siguiente"] == pytest.approx(0.0033995, rel=1e-3)
    assert r["razon_frobenius"] == pytest.approx(0.0021103, rel=1e-3)
    assert r["peso_diagonal"] == pytest.approx(0.9922, abs=1e-3)
    assert r["cota_delta"] == pytest.approx(0.004467, rel=1e-3)
    assert r["indice_menor_delta"] == r["indice_direccion_menor"]
    assert r["razon_frobenius"] <= r["cota_delta"]
    assert r["condicion_entradas_libres"] == pytest.approx(605.47, rel=1e-3)
    assert r["condicion_frobenius"] == pytest.approx(473.88, rel=1e-3)
    assert r["razon_siguiente_frobenius"] == pytest.approx(0.0033151, rel=1e-3)
    assert r["peso_diagonal_frobenius"] == pytest.approx(0.98985, abs=1e-3)
    assert r["peso_una_varianza_frobenius"] == pytest.approx(0.98984, abs=1e-3)
    assert r["peso_una_varianza"] == pytest.approx(0.99223, abs=1e-3)
    assert r["rango_por_diferencias"][1] == 1035
    assert r["rango_por_diferencias"][2] == 1081
    assert r["rango_por_diferencias"][49] == 1081
    assert r["razon_frobenius_por_diferencias"] == pytest.approx(
        {2: 0.0011052, 10: 0.0037520, 49: 0.0021103}, rel=1e-3)


def test_huella_datos_ocde(material):
    huella = ir.huella_datos_ocde(material)
    assert huella["sha256"] == ir.SHA256_DIFERENCIAS_OCDE
    assert huella["coincide"]
    assert huella["diferencias"] == 49
    assert huella["n"] == 46
    assert huella["simetricas"]


@pytest.fixture(scope="module")
def diferencias_ocde(material):
    return ir.carga_diferencias_ocde(material)


@pytest.fixture(scope="module")
def estabilidad(diferencias_ocde):
    return ir.estabilidad_ocde(diferencias_ocde)


def test_estabilidad_ocde(estabilidad):
    r = estabilidad
    rutas = r["rutas"]
    for ruta in ("qr", "directa", "gram"):
        assert rutas[ruta]["razon"] == pytest.approx(
            0.00211026029, rel=1e-6), ruta
    # Cotas que cita la Observación de la red de la OCDE.
    assert r["diferencia_relativa_maxima_qr_directa"] < 1e-12
    assert r["diferencia_relativa_razon"]["directa"] < 1e-12
    assert r["diferencia_relativa_razon"]["gram"] < 1e-9
    assert r["diferencia_relativa_razon"]["simple"] < 1e-4
    for eps, cambio in r["perturbaciones"].items():
        assert cambio < 10 * eps, eps
    assert r["escala"] < 1e-12
    assert r["residuos_precision_extendida"]["dif_rel_min"] < 1e-12
    assert r["residuos_precision_extendida"]["dif_rel_max"] < 1e-12
    assert r["epsilon_por_condicion"] < 1e-12


def test_guarda_ocde(material, diferencias_ocde, estabilidad, tmp_path):
    rutas = ir.guarda_ocde(material, tmp_path, estabilidad=estabilidad)
    nombres = {"ocde_datos.json", "ocde_resumen.json", "ocde_operador.npz",
               "ocde_valores_singulares.csv", "ocde_direccion_debil.csv",
               "ocde_estabilidad.json"}
    assert {ruta.name for ruta in rutas} == nombres
    assert all(ruta.is_file() for ruta in rutas)

    with np.load(tmp_path / "ocde_operador.npz", allow_pickle=False) as z:
        fila, columna, valor = z["fila"], z["columna"], z["valor"]
        forma = tuple(z["forma"])
        pares = z["pares_columna"]
        indices = z["filas_t_i_j"]
    assert forma == (50715, 1081)
    assert pares.shape == (1081, 2) and indices.shape == (50715, 3)
    n, aristas = ir.red_completa(46)
    for t in (0, 24, 48):
        inicio = t * len(aristas)
        reconstruida = np.zeros((len(aristas), forma[1]))
        en_bloque = (fila >= inicio) & (fila < inicio + len(aristas))
        reconstruida[fila[en_bloque] - inicio, columna[en_bloque]] = (
            valor[en_bloque])
        np.testing.assert_array_equal(
            reconstruida,
            ir.matriz_informacion(n, aristas, [diferencias_ocde[t]]))
        np.testing.assert_array_equal(
            indices[inicio:inicio + len(aristas)],
            [(t, i, j) for i, j in aristas])

    lineas = (tmp_path / "ocde_valores_singulares.csv").read_text().splitlines()
    assert lineas[0] == "indice,entradas_libres,frobenius"
    assert len(lineas) == 1 + 1081
