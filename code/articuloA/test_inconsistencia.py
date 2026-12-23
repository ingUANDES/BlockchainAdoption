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


@pytest.mark.parametrize("nombre", NOMBRES)
def test_criterio_gradiente(nombre):
    """Q0Σ0 = ∇φ_E(Σ0), g_min ≤ d_E y ‖Σ*−Σ0‖ ≥ β0 ≥ cota explícita (σ0 = 1)."""
    n, aristas = REDES[nombre]
    dE = len(aristas)
    rng = np.random.default_rng(5)
    for _ in range(5):
        S0 = inc.covarianza_aleatoria(n, rng)
        hueco, beta, explicita, Q = inc.cota_gradiente(S0, n, aristas)
        G = inc.gradiente_jacobiano(S0, n, aristas)
        np.testing.assert_allclose(
            inc.matriz(Q @ inc.coordenadas(S0), n), G,
            atol=1e-7 * np.linalg.norm(G))
        assert hueco > 0
        assert np.linalg.norm(Q, 2) <= dE / np.linalg.eigvalsh(S0)[0] ** 2
        distancia = np.linalg.norm(inc.limite_programa(S0, n, aristas) - S0)
        assert distancia >= beta >= explicita > 0


@pytest.mark.parametrize("nombre, aristas", [
    ("cadena", inc.CADENA), ("bipartita", inc.BIPARTITA)])
def test_criterio_gradiente_sin_identificacion(nombre, aristas):
    """Con N(E) ≠ {0} la cota vale para la distancia al conjunto de mínimos."""
    n = 1 + max(max(par) for par in aristas)
    assert not inc._identificada(n, aristas)
    rng = np.random.default_rng(6)
    for _ in range(3):
        S0 = inc.covarianza_aleatoria(n, rng)
        hueco, beta, _, Q = inc.cota_gradiente(S0, n, aristas)
        assert hueco > 0
        assert inc.distancia_a_minimizadores(S0, Q, n) >= beta


@pytest.mark.parametrize("n", (3, 4, 5, 6))
def test_sin_lazos_gradiente_diagonal(n):
    """Sin lazos y Σ0 = diag(s): g_i − g_k tiene el signo de s_k − s_i."""
    aristas = inc.completa_sin_lazos(n)
    s = np.random.default_rng(7).dirichlet(np.full(n, 2.0))
    g = np.diag(inc.gradiente_jacobiano(np.diag(s), n, aristas))
    for i in range(n):
        for k in range(n):
            if i != k:
                suma = sum(1 / ((s[i] + s[j]) * (s[k] + s[j]))
                           for j in range(n) if j not in (i, k))
                assert g[i] - g[k] == pytest.approx((s[k] - s[i]) * suma,
                                                    abs=1e-9)
    assert np.argmin(g) == np.argmax(s)
    assert inc.cota_gradiente(np.eye(n) / n, n, aristas)[0] == pytest.approx(
        0, abs=1e-12)


@pytest.mark.parametrize("nombre", NOMBRES)
def test_emv_poblacional(nombre):
    """Λ_0 tiene su máximo en Σ0 cuando N(E) = {0}."""
    n, aristas = REDES[nombre]
    dE = len(aristas)
    rng = np.random.default_rng(8)
    S0 = inc.covarianza_aleatoria(n, rng)
    Q = inc.forma_limite(S0, n, aristas)
    f0 = inc.log_lambda(S0, Q, 1, n, aristas)
    assert f0 == pytest.approx(
        inc.logdet_red(S0, n, aristas) - dE / 2 * np.log(dE), abs=1e-9)
    for _ in range(100):
        S = inc.covarianza_aleatoria(n, rng, gl=int(rng.integers(1, n + 3)))
        assert inc.log_lambda(S, Q, 1, n, aristas) < f0
    s0 = inc.coordenadas(S0)
    gradiente = (inc.gradiente_jacobiano(S0, n, aristas)
                 - dE * inc.matriz(Q @ s0, n) / (s0 @ Q @ s0))
    assert np.linalg.norm(gradiente) < 1e-7 * dE


def test_emv_plano_en_el_nucleo():
    """Sin identificación, Λ_0 es constante en (cΣ0 + N(E)) ∩ Θ."""
    n, aristas = 3, inc.CADENA
    S0 = inc.covarianza_aleatoria(n, np.random.default_rng(9))
    Q = inc.forma_limite(S0, n, aristas)
    f0 = inc.log_lambda(S0, Q, 1, n, aristas)
    nucleo = inc._nucleo_red(n, aristas)
    assert len(nucleo) == 3
    for N in nucleo:
        eps = 0.3 * np.linalg.eigvalsh(S0)[0]
        S = (1 - eps * np.trace(N)) * S0 + eps * N
        assert np.linalg.eigvalsh(S)[0] > 0
        assert np.trace(S) == pytest.approx(1)
        assert inc.log_lambda(S, Q, 1, n, aristas) == pytest.approx(f0, abs=1e-12)


def test_emv_consistente():
    """Sin lazos, n = 3: Σ̂ se acerca a Σ0 y Σ̃ se queda cerca de Σ* ≠ Σ0."""
    n, aristas = 3, inc.completa_sin_lazos(3)
    S0 = inc.covarianza_aleatoria(n, np.random.default_rng(18))
    limite = np.linalg.norm(inc.limite_programa(S0, n, aristas) - S0)
    assert limite > 0.2
    rng = np.random.default_rng(10)
    m = 20000
    Q = inc.forma_desde_momento(
        inc.muestra_momento(S0, n, aristas, m, rng), n, aristas)
    St = inc.minimo_en_theta(Q, n)
    Sh = inc.maximizar_lambda(Q, m, n, aristas, inc._inicios(St, n, rng))[0]
    assert np.linalg.norm(Sh - S0) < 0.03
    assert abs(np.linalg.norm(St - S0) - limite) < 0.03


def test_ejemplo_triangulo_sin_lazos():
    """Sin lazos, n = 3, Σ0 = diag(1/2,1/3,1/6): Σ* = diag(16/25, 9/25, 0)."""
    aristas = inc.completa_sin_lazos(3)
    s = np.array([1 / 2, 1 / 3, 1 / 6])
    S0 = np.diag(s)
    np.testing.assert_allclose(
        np.diag(inc.gradiente_jacobiano(S0, 3, aristas)), [2.7, 3.2, 3.5],
        atol=1e-12)
    np.testing.assert_allclose(
        inc.limite_programa(S0, 3, aristas), np.diag([16 / 25, 9 / 25, 0]),
        atol=1e-8)
    x = 1 - 2 * (1 - s) ** 2 / np.sum((1 - s) ** 2)
    np.testing.assert_allclose(x, [16 / 25, 9 / 25, 0], atol=1e-12)


@pytest.mark.parametrize("nombre, n, aristas", inc.REDES_EMV)
def test_concavidad_en_omega(nombre, n, aristas):
    """F_T(Σ/σ̂) = log Λ_T(Σ) + cte, y F_T es cóncava en Ω."""
    rng = np.random.default_rng(21)
    dE = len(aristas)
    S0 = inc.covarianza_aleatoria(n, rng)
    Q = inc.forma_desde_momento(
        inc.muestra_momento(S0, n, aristas, 2 * dE, rng), n, aristas)
    for _ in range(20):
        S = inc.covarianza_aleatoria(n, rng)
        s = inc.coordenadas(S)
        Om = S * np.sqrt(dE / (s @ Q @ s))
        assert inc.criterio_omega(Om, Q, n, aristas) == pytest.approx(
            inc.log_lambda(S, Q, 1, n, aristas) + dE / 2 * (np.log(dE) - 1),
            abs=1e-10)
        O1 = inc.covarianza_aleatoria(n, rng) * rng.uniform(0.5, 5)
        O2 = inc.covarianza_aleatoria(n, rng) * rng.uniform(0.5, 5)
        medio = inc.criterio_omega((O1 + O2) / 2, Q, n, aristas)
        assert medio > (inc.criterio_omega(O1, Q, n, aristas)
                        + inc.criterio_omega(O2, Q, n, aristas)) / 2


@pytest.mark.parametrize("n, m", [(3, 2), (3, 7), (4, 3), (6, 5), (46, 49)])
def test_certificado_agente1(n, m):
    """Sin lazos, D_j = B_{1,j+1}: Ψ = (n−1)(n−2)/(2m)·e_1e_1ᵀ en
    Σ̂ = diag(0, 1/(n−1), …, 1/(n−1)), calculado sin el tensor de la red."""
    lmin, err, Psi = inc.certificado_agente1(n, m)
    assert lmin == pytest.approx(1 / (n - 1), rel=1e-12)
    assert err < 1e-11
    assert Psi[0, 0] == pytest.approx((n - 1) * (n - 2) / (2 * m), rel=1e-12)


@pytest.mark.parametrize("n, m", [(3, 2), (3, 3), (4, 3)])
def test_muestra_sin_maximo_en_theta(n, m):
    """La misma muestra con las rutinas generales: el estimador extendido es
    Σ̂ = diag(0, 1/(n−1), …, 1/(n−1)), singular, con Ψ ≠ 0."""
    aristas = inc.completa_sin_lazos(n)
    Q = inc.forma_desde_momento(inc.momento_agente1(n, m), n, aristas)
    Sd = np.diag([0.0] + [1 / (n - 1)] * (n - 1))
    res, Psi = inc.residuo_emv(Q, Sd, n, aristas)
    assert res < 1e-12
    esperado = np.zeros((n, n))
    esperado[0, 0] = (n - 1) * (n - 2) / (2 * m)
    np.testing.assert_allclose(Psi, esperado, atol=1e-12)
    np.testing.assert_allclose(Psi, inc.certificado_agente1(n, m)[2], atol=1e-12)
    rng = np.random.default_rng(22)
    Sh, res = inc.emv_extendido(
        Q, n, aristas, inc._inicios(np.eye(n) / n, n, rng))
    np.testing.assert_allclose(Sh, Sd, atol=1e-8)
    assert res < 1e-10


def test_emv_extendido_certificado():
    """Muestras pequeñas: el estimador extendido cumple la condición del Lema (b),
    es singular en parte de las muestras sin lazos y nunca con todos los pares."""
    rng = np.random.default_rng(23)
    S0 = np.diag([1 / 2, 1 / 3, 1 / 6])
    singulares = {}
    for clave, aristas in (("sin lazos", inc.completa_sin_lazos(3)),
                           ("con lazos", inc.completa_lazos(3))):
        singulares[clave] = 0
        for _ in range(15):
            Q = inc.forma_desde_momento(
                inc.muestra_momento(S0, 3, aristas, 3, rng), 3, aristas)
            inicios = inc._inicios(np.eye(3) / 3, 3, rng)
            Sh, res = inc.emv_extendido(Q, 3, aristas, inicios)
            assert res < 1e-8
            otro = inc.maximizar_lambda(Q, 1, 3, aristas, inicios)
            assert inc.log_lambda(Sh, Q, 1, 3, aristas) >= otro[1] - 1e-9
            singulares[clave] += np.linalg.eigvalsh(Sh)[0] < 1e-12
    assert singulares["sin lazos"] >= 5
    assert singulares["con lazos"] == 0
