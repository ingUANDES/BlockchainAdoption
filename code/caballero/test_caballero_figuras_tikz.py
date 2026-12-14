"""Pruebas del productor de las dos figuras TikZ.

Dos grupos, con propósitos distintos.

``test_genera_*``  comprueban que el script produce lo que debe a partir de los
                   CSV versionados, es decir los conteos y las medianas.
``test_deriva_*``  comparan el ``.tex`` QUE ESTÁ EN EL REPOSITORIO contra los
                   CSV. Son las que importan: si alguien rehace una corrida y no
                   vuelve a correr el productor, éstas fallan y la figura vieja
                   deja de pasar inadvertida, que es el problema que el script
                   existe para resolver.

Ninguna prueba escribe en ``docs/``.

Ejecutar desde la raíz del repositorio

    python -m pytest code/caballero/test_caballero_figuras_tikz.py -v
"""

import re

import numpy as np
import pytest

import caballero_figuras_tikz as fig


@pytest.fixture(scope="module")
def grupos():
    return fig.nube(fig.admisibles())


@pytest.fixture(scope="module")
def series():
    return fig.curvas()


def _coordenadas(texto):
    """Todos los bloques ``coordinates {...}`` de un .tex, ya parseados."""
    return [[(float(a), float(b))
             for a, b in re.findall(r"\(([-\d.]+),([-\d.]+)\)", bloque)]
            for bloque in re.findall(r"coordinates \{(.*?)\}", texto, re.S)]


def _tex_en_el_repo(nombre):
    return (fig.DESTINO / nombre).read_text(encoding="utf-8")


# ===================================================== generación

def test_genera_los_180_escenarios_repartidos_96_y_84(grupos):
    """La rejilla de cuatro agentes pasó de 768 a 192 combinaciones.

    Es consecuencia de los tres cambios de parámetros: se eliminó ``v_corfo``,
    $\\tau$ quedó fijo en cero y $\\lambda_A$ se recorre dentro del rango que
    declara la ELE-5 en vez de incluir valores fuera de él. De las 192 quedan
    180 admisibles, repartidas 96 y 84 entre las dos matrices.
    """
    assert [len(g["y"]) for g in grupos] == [96, 84]
    assert sum(len(g["y"]) for g in grupos) == 180


def test_genera_los_puntos_de_cada_serie_del_contrafactual(series):
    """Desde el 13-dic-2026 el barrido recorre -0,90 a 0,90 en pasos de 0,15,
    trece nodos, y cada matriz entra solo donde es definida positiva. La
    identidad los admite todos y cada variante de sensibilidad pierde uno."""
    esperado = {"identidad": 13, "equicorrelada": 12, "por ciclo": 12}
    for etiqueta, s in series.items():
        n = esperado[etiqueta]
        assert len(s["x"]) == n, etiqueta
        assert len(s["costo"]) == n and len(s["fraccion"]) == n
        assert list(s["x"]) == sorted(s["x"]), f"{etiqueta}: no viene ordenada"


def test_genera_la_nube_dentro_del_desplazamiento_declarado(grupos):
    """Cada grupo queda centrado en su abscisa, sin invadir al otro."""
    for g in grupos:
        assert np.abs(g["x"] - g["centro"]).max() <= fig.DESPLAZAMIENTO + 1e-12


def test_genera_un_sorteo_reproducible(grupos):
    """La semilla fija hace que dos corridas den la misma figura."""
    otra = fig.nube(fig.admisibles())
    for a, b in zip(grupos, otra):
        assert np.array_equal(a["x"], b["x"])


# ============================== el .tex del repositorio contra los CSV

def test_deriva_las_medianas_del_tex_coinciden_con_el_csv(grupos):
    """La guardia contra figuras viejas.

    Falla si se rehace una corrida sin volver a correr el productor. Tolerancia
    de media centésima, que es la precisión con la que el .tex escribe la
    coordenada de la mediana.
    """
    bloques = _coordenadas(_tex_en_el_repo("fig_escenarios_admisibles.tex"))
    for g, bloque in zip(grupos, bloques[2:4]):
        escrita = {y for _, y in bloque}
        assert len(escrita) == 1, "el segmento de la mediana no es horizontal"
        assert escrita.pop() == pytest.approx(g["mediana"], abs=5e-3)


def test_deriva_la_nube_del_tex_coincide_con_el_csv(grupos):
    bloques = _coordenadas(_tex_en_el_repo("fig_escenarios_admisibles.tex"))
    for g, bloque in zip(grupos, bloques[:2]):
        assert len(bloque) == len(g["y"])
        assert [y for _, y in bloque] == [round(float(v), 2) for v in g["y"]]


def test_deriva_las_curvas_del_tex_coinciden_con_el_csv(series):
    bloques = _coordenadas(_tex_en_el_repo("fig_contrafactual_curvas.tex"))
    esperado = [("identidad", "costo"), ("equicorrelada", "costo"), ("por ciclo", "costo"),
                ("identidad", "fraccion"), ("equicorrelada", "fraccion"),
                ("por ciclo", "fraccion")]
    assert len(bloques) == 6
    for (etiqueta, campo), bloque in zip(esperado, bloques):
        s = series[etiqueta]
        # Cada matriz se recorre solo donde es definida positiva, de modo que
        # el número de nodos depende de la variante.
        assert len(bloque) == len(s["x"]) >= 9, f"{etiqueta}/{campo}"
        assert [x for x, _ in bloque] == [round(float(v), 2) for v in s["x"]]
        assert [y for _, y in bloque] == [round(float(v), 1) for v in s[campo]]


def test_deriva_las_etiquetas_que_cita_el_capitulo_siguen_ahi():
    """El Capítulo 4 referencia las dos figuras por ``\\label``."""
    for nombre, etiqueta in [("fig_escenarios_admisibles.tex", "fig:escenarios-admisibles"),
                             ("fig_contrafactual_curvas.tex", "fig:contrafactual-curvas")]:
        assert f"\\label{{{etiqueta}}}" in _tex_en_el_repo(nombre)


def test_deriva_el_pie_declara_los_conteos_correctos(grupos):
    """Los tres números del pie se calculan, de modo que no pueden desfasarse."""
    texto = _tex_en_el_repo("fig_escenarios_admisibles.tex")
    n_eq, n_ci = (len(g["y"]) for g in grupos)
    assert f"uno de los {n_eq + n_ci} escenarios admisibles" in texto
    assert f"equicorrelada tiene {n_eq} escenarios" in texto
    assert f"ciclo tiene {n_ci}" in texto
