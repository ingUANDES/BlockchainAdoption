"""Pruebas de las cifras de la calibración de Sigma (Sección c3:sigma-calibracion)."""
import numpy as np
import pytest

import caballero_calibracion_sigma as cs


def test_via_b_signo_y_valor():
    assert cs.via_b_rho13() == pytest.approx(-0.9533, abs=1e-4)
    rob = cs.via_b_robustez()
    assert rob["5 de 6"][0] == pytest.approx(-1.2222, abs=1e-4)
    assert rob["5 de 6"][1] == pytest.approx(-0.6172, abs=1e-4)
    assert rob["4 de 6"][1] < 0, "el signo negativo debe mantenerse en todas las combinaciones"
    assert rob["correlacion de los cambios a y b"] == pytest.approx(0.4528, abs=1e-4)


def test_via_a_sigma23_cerca_de_cero():
    R = cs.via_a_sigma23()
    assert len(R) == 8
    assert R.rho.min() == pytest.approx(-0.118, abs=2e-3)
    assert R.rho.max() == pytest.approx(0.148, abs=2e-3)
    assert (R.ic95_inf < 0).all() and (R.ic95_sup > 0).all()


def test_indice_corfo():
    C = cs.serie_corfo()
    assert C.loc[2016, "indice_corfo"] == pytest.approx(6.054, abs=1e-3)
    assert C.loc[2023, "indice_corfo"] == pytest.approx(19.575, abs=1e-3)


def test_via_a_corfo_no_se_distingue_de_cero():
    V = cs.via_a_corfo()
    assert (V.ic95_inf < 0).all() and (V.ic95_sup > 0).all()
    s12 = V[V.entrada == "Sigma12"].rho
    s13 = V[V.entrada == "Sigma13"].rho
    assert s12.min() == pytest.approx(-0.30, abs=1e-2) and s12.max() == pytest.approx(0.16, abs=1e-2)
    assert s13.min() == pytest.approx(0.04, abs=1e-2) and s13.max() == pytest.approx(0.53, abs=1e-2)
