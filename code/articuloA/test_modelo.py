"""Pruebas del operador y del gradiente con datos sintéticos."""
import numpy as np
import pytest

from modelo import log_verosimilitud, operador, pares, residuos


@pytest.fixture
def caso():
    rng = np.random.default_rng(0)
    n = 6
    A = rng.normal(size=(n, n))
    sigma = A @ A.T + np.eye(n)
    D = rng.normal(size=(5, n, n))
    D = (D + D.transpose(0, 2, 1)) * (1 - np.eye(n))
    return sigma, D, rng


def test_operador_coincide_con_la_formula_matricial(caso):
    sigma, D, _ = caso
    i, j = pares(sigma.shape[0])
    np.testing.assert_allclose(D[:, i, j] @ operador(sigma).T,
                               residuos(sigma, D)[:, i, j])


def test_gradiente_coincide_con_diferencias_finitas(caso):
    sigma, D, rng = caso
    H = rng.normal(size=sigma.shape)
    H = H + H.T
    _, G = log_verosimilitud(sigma, D, con_gradiente=True)
    h = 1e-6
    numerico = (log_verosimilitud(sigma + h * H, D)
                - log_verosimilitud(sigma - h * H, D)) / (2 * h)
    assert np.sum(G * H) == pytest.approx(numerico, rel=1e-6)


def test_verosimilitud_invariante_a_la_escala(caso):
    sigma, D, _ = caso
    assert log_verosimilitud(3.7 * sigma, D) == pytest.approx(
        log_verosimilitud(sigma, D))
