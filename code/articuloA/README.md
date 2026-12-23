# Artículo A: cálculos sobre Jalan, Chakrabarti y Sarkar (2024)

Seguimiento en el [issue #10](https://github.com/ingUANDES/BlockchainAdoption/issues/10).
El material suplementario de los autores
([10.1287/opre.2022.0678](https://doi.org/10.1287/opre.2022.0678),
`opre.2022.0678.sm2.zip`) no se versiona: los scripts que lo usan reciben la
ruta a su carpeta `code`, la que contiene `data/oecd/`.

Las cifras de referencia son las del cuaderno
`articuloA_verificacion_20261221.ipynb` (21-12-2026, no verificable desde el
repo). Lo que aquí se llama «programa de la Proposición 1» es la variante con la
diagonal prohibida (suplemento, A.9, Observación 1), que es la que resuelve el
código de los autores; no suma los términos de la diagonal.

```bash
pip install -r entorno.txt
pytest . --material <ruta>/code      # o la variable JCS_CODE
```

Sin el material, pytest omite las pruebas de cifras y termina sin fallos.
Los `.txt` de `resultados/` son la salida en pantalla redirigida
(`python reproducir.py <ruta>/code > resultados/reproducir.txt`).
El cuaderno corrió con numpy 2.5.3 y pandas 3.0.5; `entorno.txt` fija las
versiones con que se generaron las salidas de aquí.

Las salidas de `resultados/` se generaron con el código del commit 441a616,
salvo `inconsistencia.txt`, que se generó con el del commit 6b131f8.

| Script | Qué calcula | Salida en `resultados/` |
|---|---|---|
| `reproducir.py <ruta>` | Σ publicada, programa de la Proposición 1, máxima verosimilitud | `reproducir.txt` |
| `sensibilidad.py <ruta>` | El óptimo de la Proposición 1 bajo tres formulaciones | `sensibilidad.txt` |
| `poblacional.py` | Óptimo poblacional, n = 46 | `poblacional.txt` |
| `inconsistencia.py` | Límite del programa de la Proposición 1: condiciones de Karush-Kuhn-Tucker exactas, tabla n = 46 y contraste de la [sección de inconsistencia](../../paper/articuloA/secciones/inconsistencia.tex) (issue #12) | `inconsistencia.txt` |
| `montecarlo.py` | Monte Carlo con todas las aristas | `montecarlo_prop1_jalan.csv` |
| `simulacion_ocde.py <ruta>` | Diseño OCDE, dos réplicas | `bootstrap_oecd_design_sdp_vs_mle.csv` |
| `deteccion.py <ruta>` | Detección de fuente | `source_detection_oecd_recheck.csv` |

`modelo.py`, `estimadores.py` y `material.py` son los módulos comunes.

Convenciones y advertencias sobre las cifras:

- La log-verosimilitud omite −(N/2)·ln 2π (N = 50.715);
  `log_verosimilitud(..., constante=True)` lo incluye. Las diferencias entre
  matrices Σ no cambian.
- El «objetivo (i<j)» suma cada par una vez: es la mitad del objetivo de la
  Proposición 1.
- La Σ publicada tiene traza 1,0195: los autores suman 5·10⁻⁴·I a la salida del
  solver (`or-figures.ipynb`, celda 30). Su objetivo (i<j) es 1,15·10⁸; llevada
  a traza uno, 1,103·10⁸, que es la cifra comparable con el 5,45·10⁷ del
  programa resuelto.
- En el óptimo de la Proposición 1 hay valores propios casi nulos. El objetivo y
  el rango efectivo son estables; la log-verosimilitud y el número de valores
  propios bajo 10⁻⁶ cambian con la formulación y la precisión del solver
  ([salida](resultados/sensibilidad.txt)).
- En la máxima verosimilitud, el valor propio mínimo depende de dónde se detiene
  el optimizador: no es una cifra citable.
- En `poblacional.txt`, la razón estimada depende de la precisión del solver
  cuando el óptimo tiene valores propios nulos, lo que ocurre con las razones
  verdaderas 100 y 4228: las cifras exactas están en la sección «Tabla
  poblacional con n = 46» de
  [`inconsistencia.tex`](../../paper/articuloA/secciones/inconsistencia.tex).
