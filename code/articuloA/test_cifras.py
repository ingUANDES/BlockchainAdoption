"""Cifras de referencia del chat del 21-12-2026 (issue #10).

    pytest code/articuloA --material <ruta>/code

El programa de la Proposición 1 y la máxima verosimilitud tardan unos minutos.
"""
import numpy as np
import pytest

from deteccion import tabla
from estimadores import maxima_verosimilitud, resolver_proposicion1
from material import cargar_diferencias, cargar_sigmas
from modelo import (espectro, log_verosimilitud, objetivo_proposicion1,
                    rango_efectivo)
from poblacional import optimo_poblacional


@pytest.fixture(scope="module")
def datos(material):
    return cargar_diferencias(material), cargar_sigmas(material)[0]


@pytest.fixture(scope="module")
def sdp(datos):
    S, estado = resolver_proposicion1(datos[0])
    assert estado == "optimal"
    return S


@pytest.fixture(scope="module")
def mle(datos):
    D, S0 = datos
    return maxima_verosimilitud(D, inicial=(S0 + S0.T) / 2)[0]


def test_sigma_publicada(datos):
    D, S0 = datos
    e = espectro(S0)
    assert np.trace(S0) == pytest.approx(1.0195, abs=5e-5)
    assert e[0] == pytest.approx(0.2748, abs=5e-5)
    assert e[-1] == pytest.approx(6.545e-5, abs=5e-9)
    assert rango_efectivo(S0) == pytest.approx(7.3, abs=0.05)
    assert objetivo_proposicion1(S0, D) / 2 == pytest.approx(1.15e8, rel=5e-3)
    assert log_verosimilitud(S0, D) == pytest.approx(-443295.7, abs=0.1)


def test_programa_de_la_proposicion1(datos, sdp):
    D = datos[0]
    assert objetivo_proposicion1(sdp, D) / 2 == pytest.approx(5.45e7, rel=1e-3)
    assert int(np.sum(espectro(sdp) < 1e-6)) == 7
    # Depende de los valores propios casi nulos: vale para la formulación del
    # cuaderno y las versiones de entorno.txt (ver sensibilidad.py).
    assert log_verosimilitud(sdp, D) == pytest.approx(-464817.5, abs=1.0)


def test_maxima_verosimilitud(datos, mle):
    assert log_verosimilitud(mle, datos[0]) == pytest.approx(-410070.9, abs=0.05)
    assert rango_efectivo(mle) == pytest.approx(13.7, abs=0.05)


def test_deteccion_de_fuente(material):
    t = tabla(material).set_index("m")
    # m: (autores top1: todas, fuera de la diagonal, diagonales;
    #     propio top1; autores top10; propio top10)
    esperado = {
        0: (0.911, 0.909, 1.000, 0.913, 1.000, 1.000),
        46: (0.001, 0.000, 0.043, 0.264, 0.012, 0.601),
        71: (0.784, 0.780, 1.000, 0.791, 0.940, 0.950),
        96: (0.802, 0.798, 1.000, 0.803, 0.978, 0.980),
    }
    columnas = ["authors_top1_all", "authors_top1_offdiag",
                "authors_top1_diagsources", "consistent_top1", "authors_top10",
                "consistent_top10"]
    for m, valores in esperado.items():
        np.testing.assert_allclose(t.loc[m, columnas].to_numpy(float), valores,
                                   atol=5e-4, err_msg=f"m = {m}")


def test_optimo_poblacional():
    """Sección 1 del cuaderno; no usa el material de los autores."""
    for c, razon in [(10, 243), (100, 2.64e7)]:
        l0 = np.geomspace(c, 1, 46)
        l = optimo_poblacional(l0 / l0.sum())
        assert l[0] / l[-1] == pytest.approx(razon, rel=5e-3)
