"""Identidades de inconsistencia.py con tolerancias explícitas.

    python -m pytest test_inconsistencia.py -q
"""
from fractions import Fraction

import numpy as np
import pytest

import inconsistencia as inc

NOMBRES = [nombre for nombre, _, _ in inc.redes_prueba()]
REDES = dict((nombre, (n, aristas)) for nombre, n, aristas in inc.redes_prueba())

# c: (soporte con todos los pares, soporte sin lazos con Σ0 diagonal)
SOPORTES = {1: (46, 46), 3: (46, 46), 10: (46, 46), 100: (44, 42),
            4228: (44, 43)}


@pytest.mark.parametrize("c", SOPORTES)
@pytest.mark.parametrize("lazos", (True, False))
def test_tabla_n46(c, lazos):
    l0 = np.geomspace(c, 1, 46)
    l0 /= l0.sum()
    x, k, f, holgura = inc.optimo_kkt(l0, lazos)
    assert k == SOPORTES[c][0 if lazos else 1]
    assert np.sum(x > 0) == k and x.sum() == pytest.approx(1, abs=1e-12)
    h = inc.matriz_kkt(l0, lazos) @ x
    assert h.min() >= f * (1 - 1e-9)
    minimo_z, holgura_mp = inc.certificar_kkt(l0, lazos)
    assert minimo_z > 0 and holgura_mp > 0


# sin lazos y n = 2 no hay identificación
@pytest.mark.parametrize("n, lazos", [(2, True)] + [
    (n, lazos) for n in (3, 5, 10, 46) for lazos in (True, False)])
def test_dos_niveles(n, lazos):
    for r in (0.05, 0.09, 0.1, 0.38, 0.39, 0.414, 0.415, 0.9):
        l = np.r_[np.ones(n - 1), r]
        x = inc.optimo_kkt(l / l.sum(), lazos)[0]
        assert x[-1] / x[0] == pytest.approx(inc.dos_niveles(n, r, lazos),
                                             abs=1e-12)


@pytest.mark.parametrize("n, lazos, umbral", [
    (5, True, 0.0954451), (46, True, 0.3831285), (3, False, np.sqrt(2) - 1),
    (46, False, np.sqrt(2) - 1)])
def test_umbrales(n, lazos, umbral):
    for factor, soporte in ((1 - 1e-5, n - 1), (1 + 1e-5, n)):
        l = np.r_[np.ones(n - 1), umbral * factor]
        assert inc.optimo_kkt(l / l.sum(), lazos)[1] == soporte


def test_ejemplo_5_5_2():
    s = np.array([5, 5, 2]) / 12
    np.testing.assert_allclose(inc.optimo_kkt(s, lazos=False)[0],
                               [0.5, 0.5, 0], atol=1e-14)
    S = inc.limite_programa(np.diag(s), 3, inc.completa_sin_lazos(3),
                            forzar_sdp=True)
    np.testing.assert_allclose(S, np.diag([0.5, 0.5, 0]), atol=1e-9)


@pytest.mark.parametrize("nombre", NOMBRES)
def test_punto_consistencia(nombre):
    n, aristas = REDES[nombre]
    r17 = np.sqrt(17)
    if nombre.startswith("completa"):
        esperado = np.full(n, 1 / n)
    elif nombre.startswith("triángulo"):
        esperado = [(1 + r17) / 8, (7 - r17) / 16, (7 - r17) / 16]
    else:
        esperado = np.eye(n)[0]
    np.testing.assert_allclose(inc.punto_consistencia(n, aristas), esperado,
                               atol=1e-12)


@pytest.mark.parametrize("nombre", NOMBRES)
def test_gradiente_en_identidad(nombre):
    n, aristas = REDES[nombre]
    m = np.bincount(np.array(aristas).ravel(), minlength=n)
    np.testing.assert_allclose(
        inc.gradiente_jacobiano(np.eye(n) / n, n, aristas),
        n / 2 * np.diag(m), atol=1e-12)


@pytest.mark.parametrize("lazos", (True, False))
def test_duplicacion(lazos):
    n = 4
    aristas = (inc.completa_lazos if lazos else inc.completa_sin_lazos)(n)
    H = inc._traza_nula(n, np.random.default_rng(1))
    errores = []
    for eps in (1e-2, 1e-3):
        S = inc.limite_programa(np.eye(n) / n + eps * H, n, aristas)
        errores.append(np.linalg.norm((S - np.eye(n) / n) / eps - 2 * H))
    assert errores[0] < 0.05
    assert errores[1] == pytest.approx(errores[0] / 10, rel=0.1)


def test_cota_estabilidad():
    rng = np.random.default_rng(2)
    for _, aristas, S0 in inc.casos_asintotica():
        Q0 = inc.forma_limite(S0, 3, aristas)
        rho = np.linalg.eigvalsh(Q0)[0]
        S = inc.minimo_en_theta(Q0, 3)
        for m in (5, 100):
            Q = inc.forma_desde_momento(
                inc.muestra_momento(S0, 3, aristas, m, rng), 3, aristas)
            d = np.linalg.norm(inc.minimo_en_theta(Q, 3) - S)
            assert d <= np.linalg.norm(Q - Q0, 2) / rho + 1e-8


@pytest.mark.parametrize("nombre", NOMBRES)
def test_jacobiano_menor(nombre):
    n, aristas = REDES[nombre]
    rng = np.random.default_rng(3)
    for _ in range(5):
        S0 = inc.covarianza_aleatoria(n, rng)
        S = inc.limite_programa(S0, n, aristas)
        det0 = np.linalg.det(inc.operador_red(S0, n, aristas))
        assert np.linalg.det(inc.operador_red(S, n, aristas)) < det0


def test_limite_mal_condicionado():
    """Σ0 casi singular: en doble precisión salía det L(Σ*) > det L(Σ0)."""
    l = np.array([5.49e-8, 0.0847, 0.109, 0.8063])
    l /= l.sum()
    V = np.linalg.qr(np.random.default_rng(4).standard_normal((4, 4)))[0]
    aristas = inc.completa_lazos(4)
    S0 = (V * l) @ V.T
    exacta = (V * inc.optimo_kkt(l)[0]) @ V.T
    np.testing.assert_allclose(inc.limite_programa(S0, 4, aristas), exacta,
                               atol=1e-7)


def test_contraejemplo_mayorizacion():
    """Sin lazos, n = 4, Σ0 no diagonal: Σ* exacta y sin mayorización."""
    S = inc.limite_racional_sin_lazos(inc.CONTRAEJEMPLO)
    D = 608139611
    assert S[0][0] == S[1][1] == S[2][2] == Fraction(201731600, D)
    assert S[0][1] == S[0][2] == S[1][2] == Fraction(189999600, D)
    assert S[3][3] == Fraction(2944811, D)
    assert S[0][3] == S[1][3] == S[2][3] == 0
    assert inc._menores_positivos(S)
    # valores propios exactos por la estructura de bloques
    w0 = [Fraction(220, 301), Fraction(40, 301), Fraction(40, 301),
          Fraction(1, 301)]
    w = [S[0][0] + 2 * S[0][1], S[0][0] - S[0][1], S[0][0] - S[0][1], S[3][3]]
    assert sum(w[:3]) < sum(w0[:3]) and w[3] > w0[3]
    F0 = np.array(inc.CONTRAEJEMPLO, float)
    F = np.array(S, float)
    Q = inc.forma_limite(F0, 4, inc.completa_sin_lazos(4))
    assert inc.residuo_kkt(Q, F) < 1e-12


def test_identidad_n4():
    assert inc.comprobar_identidad_n4() == 0
