"""Pruebas de la verificación simbólica del lema de verosimilitud.

    python -m pytest code/articuloA/test_lema_verosimilitud_sympy.py -q
"""

import pytest
import sympy as sp

import lema_verosimilitud_sympy as lema


def test_c1_forma_reducida():
    datos = lema.comprobar_c1()
    assert set(datos["identidades"]) == set(lema.CASOS)
    assert set(datos["instancias"]) == {"n3_todos", "n3_ocde"}


def test_c2_matriz_del_operador():
    assert set(lema.comprobar_c2()) == set(lema.CASOS)


def test_c3_determinantes():
    datos = lema.comprobar_c3()
    constantes = {caso for caso, d in datos.items() if d["constante"]}
    assert constantes == {"n2_arista12"}
    assert datos["n2_arista12"]["valor"] == 1


def test_c4_normalizacion():
    assert set(lema.comprobar_c4()) == {"n2_arista12", "n2_todos"}


def test_c5_gradiente_del_jacobiano():
    lema.comprobar_c5()


def test_c6_gradiente_del_objetivo():
    lema.comprobar_c6()


@pytest.mark.parametrize("funcion", [
    lema.comprobar_c7_diagonal,
    lema.comprobar_c7_gradientes,
    lema.comprobar_c7_n2,
])
def test_c7_identidades(funcion):
    funcion()


def test_c7_minimizador_n3():
    datos = lema.comprobar_c7_n3()
    assert sum(datos["s"]) == 1
    assert all(v > 0 for v in datos["s"])
    assert datos["s"] != datos["lambda"]
    assert datos["razon_lambda"] == sp.Integer(3)
