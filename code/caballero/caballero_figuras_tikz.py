"""Productor de las dos figuras TikZ del Capítulo 4.

Las figuras se agregaron al documento con las coordenadas escritas a mano, de
modo que si las corridas se rehacían quedaban viejas sin que nada lo avisara.
Este script las regenera desde los dos CSV versionados, que son la misma fuente
que sustenta las tablas, y así la figura y la tabla no pueden separarse.

Escribe

    docs/MemoriasTesis/Caballero/fig_escenarios_admisibles.tex
    docs/MemoriasTesis/Caballero/fig_contrafactual_curvas.tex

El pie y la etiqueta de cada figura se conservan literales, porque el Capítulo 4
las referencia por ``\\label``. Lo único que el script calcula son las
coordenadas y las dos medianas.

Ejecutar desde la raíz del repositorio, sin variables de entorno

    python code/caballero/caballero_figuras_tikz.py

Sobre el desplazamiento horizontal de la nube. Los escenarios comparten muchos
valores de cuota, de modo que sin desplazamiento los puntos se superponen y la
densidad no se ve. Se usa un desplazamiento uniforme en más menos 0,17 con
semilla fija, sorteado primero para la matriz equicorrelada y después para la
de ciclo, para que la figura sea idéntica en cada corrida. La semilla no tiene
ningún contenido, sólo fija el sorteo.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import caballero_caso_chileno as cc  # noqa: E402  rango e intervalo de lambda_A

RAIZ = Path(__file__).resolve().parents[2]
CSV_CASO = RAIZ / "code/caballero/caballero_caso_chileno_resultados.csv"
CSV_CONTRA = RAIZ / "code/caballero/caballero_contrafactual_resultados.csv"
DESTINO = RAIZ / "docs/MemoriasTesis/Caballero"

#: Parámetros del desplazamiento de la nube. No son resultados.
SEMILLA = 7
DESPLAZAMIENTO = 0.17

#: Orden de las dos matrices, que fija también el orden del sorteo.
GRUPOS = [("neutra", 1, "equicorrelada"), ("economica", 2, "por ciclo")]


def _coma(x, dec=1):
    """Número con coma decimal, que es la convención del documento."""
    return f"{x:.{dec}f}".replace(".", ",")


def admisibles(ruta=CSV_CASO):
    """Los escenarios admisibles del caso principal.

    El criterio es el mismo que usa la corrida y que su encabezado declara:
    margen del intermediario positivo y arista de la red Alternativa no
    negativa. La columna booleana vuelve del CSV como texto, de modo que hay
    que convertirla antes de negarla; hacerlo con ``~`` directamente sobre la
    columna produce un entero sin sentido en vez de una máscara.
    """
    d = pd.read_csv(ruta)
    rango = d[d["bloque"] == "rango"]
    negativa = (rango["arista_A_negativa"].astype(str).str.strip().str.lower()
                .isin(["true", "1", "1.0"]))
    return rango[(rango["margen_ifnb"] > 0) & (~negativa)]


def nube(adm):
    """Coordenadas de la nube y mediana de cada grupo."""
    rng = np.random.default_rng(SEMILLA)
    salida = []
    for sigma, centro, _ in GRUPOS:
        y = 100 * adm[adm["sigma"] == sigma]["adopcion_A"].values
        x = centro + rng.uniform(-DESPLAZAMIENTO, DESPLAZAMIENTO, len(y))
        salida.append(dict(sigma=sigma, centro=centro, x=x, y=y,
                           mediana=float(np.median(y))))
    return salida


def tex_escenarios(grupos):
    marcas = []
    for g in grupos:
        puntos = " ".join(f"({a:.3f},{b:.2f})" for a, b in zip(g["x"], g["y"]))
        marcas.append(
            "\\addplot[only marks, mark=*, mark size=1.4pt, draw=none,\n"
            "         fill=blue!45!black, fill opacity=0.45] coordinates {"
            + puntos + " };")
    lineas, nodos = [], []
    for g in grupos:
        c, m = g["centro"], g["mediana"]
        lineas.append("\\addplot[red!75!black, line width=1.8pt, mark=none]\n"
                      f"  coordinates {{({c - 0.26:.2f},{m:.2f}) ({c + 0.26:.2f},{m:.2f})}};")
        nodos.append("\\node[red!75!black, font=\\small, anchor=west] at "
                     f"(axis cs:{c + 0.30:.2f},{m:.2f}) {{{_coma(m)}\\%}};")
    n_eq, n_ci = (len(g["y"]) for g in grupos)
    return f"""%% Nube de los {n_eq + n_ci} escenarios admisibles. Generada desde
%% code/caballero/caballero_caso_chileno_resultados.csv.
\\begin{{figure}}[H]
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
    width=0.80\\textwidth,
    height=0.46\\textwidth,
    xmin=0.5, xmax=2.6,
    ymin=-3, ymax=58,
    xtick={{1,2}},
    xticklabels={{equicorrelada, por ciclo}},
    ylabel={{Cuota de la red Alternativa (\\%)}},
    ytick={{0,10,20,30,40,50}},
    tick label style={{font=\\small}},
    label style={{font=\\small}},
]
{marcas[0]}
{marcas[1]}
{lineas[0]}
{lineas[1]}
{nodos[0]}
{nodos[1]}
\\end{{axis}}
\\end{{tikzpicture}}
\\caption[Cuota de la red Alternativa sobre los escenarios admisibles]{{Cuota de
la actividad que el modelo asigna a la red Alternativa, con un punto por cada
uno de los {n_eq + n_ci} escenarios admisibles y la mediana de cada grupo en rojo. El
grupo de la matriz equicorrelada tiene {n_eq} escenarios y el de la matriz por
ciclo tiene {n_ci}. La dispersión horizontal dentro de cada grupo es un
desplazamiento aleatorio que separa puntos de igual valor. Elaboración propia.}}
\\label{{fig:escenarios-admisibles}}
\\end{{figure}}
"""


def curvas(ruta=CSV_CONTRA):
    """Las dos series de cada panel, ordenadas por la covarianza supuesta."""
    d = pd.read_csv(ruta)
    sg = d[d["bloque"] == "sigma_corfo_mipyme"].sort_values("sigma_cm")
    salida = {}
    for etiqueta in ("identidad", "equicorrelada", "por ciclo"):
        s = sg[sg["sigma"] == etiqueta]
        salida[etiqueta] = dict(
            x=s["sigma_cm"].values,
            costo=100 * s["brecha_relativa"].values,
            fraccion=100 * s["fraccion"].values)
    return salida


def tex_contrafactual(series):
    def serie(etiqueta, campo, estilo):
        s = series[etiqueta]
        pts = " ".join(f"({a:.2f},{b:.1f})" for a, b in zip(s["x"], s[campo]))
        return (f"\\addplot[{estilo}]\n  coordinates {{" + pts + " };\n"
                f"\\addlegendentry{{{etiqueta}}}")

    sup = "\n".join([
        serie("identidad", "costo", "black, line width=1.3pt, mark=*, mark size=1.7pt"),
        serie("equicorrelada", "costo", "red!75!black, line width=0.8pt, mark=square*, mark size=1.4pt, densely dotted"),
        serie("por ciclo", "costo", "orange!85!black, line width=1pt, mark=triangle*, mark size=2pt, dashed"),
    ])
    inf = "\n".join([
        serie("identidad", "fraccion", "black, line width=1.3pt, mark=*, mark size=1.7pt"),
        serie("equicorrelada", "fraccion", "green!35!black, line width=0.8pt, mark=square*, mark size=1.4pt, densely dotted"),
        serie("por ciclo", "fraccion", "teal!70!black, line width=1pt, mark=diamond*, mark size=2pt, dashed"),
    ])
    return f"""%% Costo del mandato y fracción recuperada, caso base y dos matrices de
%% sensibilidad. Generada desde
%% code/caballero/caballero_contrafactual_resultados.csv.
\\begin{{figure}}[H]
\\centering
\\begin{{tikzpicture}}
\\begin{{groupplot}}[
    group style={{group size=2 by 1, horizontal sep=1.9cm}},
    width=0.48\\textwidth,
    height=0.42\\textwidth,
    xmin=-0.97, xmax=0.97,
    xlabel={{Covarianza entre CORFO y la MiPyME}},
    title style={{font=\\small}},
    tick label style={{font=\\footnotesize}},
    label style={{font=\\footnotesize}},
    legend style={{font=\\scriptsize, draw=none, fill=none}},
]
\\nextgroupplot[
    title={{Costo del mandato}},
    ymin=30, ymax=95, ytick={{40,60,80}},
    ylabel={{\\% del bienestar sin restricción}},
    legend style={{at={{(0.5,0.97)}}, anchor=north}}]
{sup}
\\nextgroupplot[
    title={{Fracción recuperada}},
    ymin=-160, ymax=90, ytick={{-150,-100,-50,0,50}},
    extra y ticks={{0}}, extra y tick style={{grid=major, grid style={{black!40, dashed}}}},
    ylabel={{\\% del costo del mandato}},
    legend style={{at={{(0.5,0.04)}}, anchor=south}}]
{inf}
\\end{{groupplot}}
\\end{{tikzpicture}}
\\caption[Costo del mandato y fracción recuperada]{{Costo del mandato de segundo
piso, en el panel izquierdo, y fracción de ese costo que recupera la red
Alternativa, en el derecho, según la covarianza entre CORFO y la MiPyME, en el
punto central de los intervalos de tasas y con beneficio de transparencia nulo.
La línea continua es el caso base, la matriz identidad, y las punteadas son las
dos matrices de sensibilidad, que se recorren solo donde son definidas
positivas. Los dos paneles no comparten denominador, puesto que el izquierdo es porcentaje
del bienestar sin restricción y el derecho es porcentaje de ese costo. Los
valores exactos están en la Tabla~\\ref{{tab:contrafactual-sigma}}. Elaboración
propia.}}
\\label{{fig:contrafactual-curvas}}
\\end{{figure}}
"""



def friccion(ruta=CSV_CONTRA):
    """Fracción recuperada como función de la fricción de acceso.

    Es la dimensión que la figura de covarianza no muestra y es donde cae el
    resultado de la fuente, puesto que su ejercicio ilustrativo no incorpora
    fricción y por lo tanto vive en el extremo izquierdo de esta curva.
    """
    d = pd.read_csv(ruta)
    f = d[d["bloque"] == "lambda_A_fino"].sort_values("lambda_A")
    salida = {}
    for etiqueta in ("identidad", "equicorrelada", "por ciclo"):
        s = f[f["sigma"] == etiqueta]
        salida[etiqueta] = dict(x=s["lambda_A"].values,
                                y=100 * s["fraccion"].values)
    # Extremos del rango admisible de Sigma(CORFO,MiPyME). Sin ellos la figura
    # invita a leer la cercanía de las tres matrices como robustez frente a la
    # covarianza, y no lo es, puesto que las tres caen en la misma región benigna.
    import caballero_contrafactual_mandato as _cm
    import caballero_corrida_contrafactual as _crc
    M = _crc._M_central()
    xs = salida["identidad"]["x"]
    for v in EXTREMOS_FIG:
        S = _cm.sigmas3(sigma_corfo_mipyme=v)["identidad"]
        salida[f"sigma={v}"] = dict(
            x=xs,
            y=np.array([100 * _cm.fraccion_recuperada(S, M, float(L), 0.0)["fraccion"]
                        for L in xs]))
    return salida


#: Valores de Sigma(CORFO,MiPyME) con que el pie de la figura de fricción mide
#: cuánto importa esa entrada. Con la identidad la respuesta es simétrica, de
#: modo que basta un valor a cada lado del cero.
EXTREMOS_FIG = (-0.75, 0.75)


def cm_rango():
    return EXTREMOS_FIG


def tex_friccion(series, rango, central, rango_sigma=None):
    """Figura del Capítulo 4, con el punto de la fuente marcado en el origen."""
    if rango_sigma is None:
        rango_sigma = cm_rango()

    def _pts(etiqueta):
        s = series[etiqueta]
        return " ".join(f"({a:.3f},{b:.1f})" for a, b in zip(s["x"], s["y"]))

    def serie(etiqueta, estilo):
        return (f"\\addplot[{estilo}]\n  coordinates {{" + _pts(etiqueta) + " };\n"
                f"\\addlegendentry{{{etiqueta}}}")

    def serie_simple(etiqueta, estilo):
        """Curva sin entrada de leyenda, para los extremos del rango."""
        return (f"\\addplot[{estilo}, forget plot]\n  coordinates {{"
                + _pts(etiqueta) + " };")

    lo, hi = rango
    eq = series["identidad"]
    ext = [series[f"sigma={v}"] for v in rango_sigma]
    j = int(np.argmin(np.abs(eq["x"] - central)))
    amp = max(abs(eq["y"][j] - e["y"][j]) for e in ext)
    y_central = float(np.interp(central, eq["x"], eq["y"]))
    return f"""%% Fracción recuperada frente a la fricción de acceso. Generada desde
%% code/caballero/caballero_contrafactual_resultados.csv, bloque lambda_A_fino.
\\begin{{figure}}[H]
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
    width=0.82\\textwidth, height=0.42\\textwidth,
    xmin=-0.03, xmax=1.02, ymin=-32, ymax=112,
    xlabel={{Fricción de acceso $\\lambda_A$}},
    ylabel={{\\% del costo del mandato que se recupera}},
    tick label style={{font=\\small}}, label style={{font=\\small}},
    legend style={{font=\\small, draw=none, fill=none}},
    legend pos=north east,
    ytick={{-25,0,25,50,75,100}},
    axis lines=left, clip=true,
]
\\addplot[draw=none, fill=blue!7] coordinates
  {{({lo},-32) ({hi},-32) ({hi},112) ({lo},112)}} \\closedcycle;
\\addplot[black!45, line width=0.6pt, dashed] coordinates {{(-0.03,0) (1.02,0)}};
{serie("identidad", "black, line width=1.3pt, mark=*, mark size=1.5pt")}
{serie("equicorrelada", "green!35!black, line width=0.8pt, mark=square*, mark size=1.3pt, densely dotted")}
{serie("por ciclo", "teal!70!black, line width=0.8pt, mark=diamond*, mark size=1.8pt, dashed")}
\\addplot[only marks, mark=*, mark size=3pt, red!75!black] coordinates {{(0,100)}};
\\node[font=\\small, anchor=west, red!75!black] at (axis cs:0.055,104)
  {{Venegas, sin fricción}};
\\node[font=\\small, anchor=north] at (axis cs:{(lo+hi)/2:.3f},-6)
  {{intervalo ELE-5}};
\\addplot[only marks, mark=*, mark size=2.2pt, black] coordinates
  {{({central},{y_central:.1f})}};
\\node[font=\\small, anchor=south west] at (axis cs:{central},{y_central+3:.1f})
  {{valor central, {_coma(y_central)}\\%}};
\\end{{axis}}
\\end{{tikzpicture}}
\\caption[Recuperación frente a la fricción de acceso]{{Fracción del costo del
mandato que recupera la red Alternativa, según la fricción de acceso
$\\lambda_A$, en el punto central de los intervalos de tasas y con beneficio de
transparencia nulo. El punto rojo es el escenario de
\\textcite{{venegas_dual_network_2024}}, que no incorpora fricción y donde la
recuperación vale cien por ciento por la identidad que documenta la
Sección~\\ref{{c4:prediccion-contrafactual}}. La banda es el intervalo que la
Sección~\\ref{{c3:supuesto-lambda}} ancla en la ELE-5. La curva cruza cero en la
fricción de equilibrio, por sobre la cual sostener la red Alternativa cuesta más
que el propio mandato. La línea continua es el caso base, la matriz identidad,
y las otras dos son las matrices de sensibilidad. Las tres quedan cerca sobre
este eje, y esa cercanía no debe leerse como independencia respecto de la
covarianza. Lo que muestra es que la forma de la matriz importa poco sobre este
eje, mientras que el nivel de la entrada $\\Sigma_{{\\text{{CORFO,MiPyME}}}}$
importa mucho, dado que llevarla de cero a $\\pm 0{{,}}75$ con la identidad
baja la recuperación {amp:.0f} puntos porcentuales en este mismo valor de
fricción. Esa
otra dimensión es la que recorre la Figura~\\ref{{fig:contrafactual-curvas}}.
Elaboración propia, con el punto rojo de \\textcite{{venegas_dual_network_2024}}.}}
\\label{{fig:recuperacion-friccion}}
\\end{{figure}}
"""

def main(destino=DESTINO):
    grupos = nube(admisibles())
    series = curvas()
    escritos = []
    fr = friccion()
    import caballero_contrafactual_mandato as _cm2
    for nombre, texto in [("fig_escenarios_admisibles.tex", tex_escenarios(grupos)),
                          ("fig_contrafactual_curvas.tex", tex_contrafactual(series)),
                          ("fig_recuperacion_friccion.tex",
                           tex_friccion(fr, cc.LAMBDA_A_RANGO, cc.LAMBDA_A_PROPUESTO,
                                        EXTREMOS_FIG))]:
        (Path(destino) / nombre).write_text(texto, encoding="utf-8")
        escritos.append(nombre)
    print(f"  escenarios admisibles: {sum(len(g['y']) for g in grupos)} puntos "
          f"({', '.join(str(len(g['y'])) + ' ' + g['sigma'] for g in grupos)})")
    for g in grupos:
        print(f"    mediana {g['sigma']:10s} {g['mediana']:.4f} %")
    for etiqueta, s in series.items():
        print(f"  contrafactual {etiqueta:14s} {len(s['x'])} puntos por panel")
    print("  escritos: " + ", ".join(escritos))
    return grupos, series


if __name__ == "__main__":
    sys.exit(0 if main() else 0)
