# Artículo A: cálculos sobre Jalan, Chakrabarti y Sarkar (2024)

Seguimiento en el [issue #10](https://github.com/ingUANDES/BlockchainAdoption/issues/10).
El material suplementario de los autores
([10.1287/opre.2022.0678](https://doi.org/10.1287/opre.2022.0678),
`opre.2022.0678.sm2.zip`) no se versiona: cada script recibe la ruta a su
carpeta `code`, la que contiene `data/oecd/`.

```bash
pip install -r entorno.txt
pytest . --material <ruta>/code      # o la variable JCS_CODE
```

Las salidas de `resultados/` se generaron con el código del commit 1a4ba07.

| Script | Qué calcula | Salida en `resultados/` |
|---|---|---|
| `reproducir.py <ruta>` | Σ publicada, programa de la Proposición 1, máxima verosimilitud | `reproducir.txt` |
| `sensibilidad.py <ruta>` | El óptimo de la Proposición 1 bajo tres formulaciones | `sensibilidad.txt` |
| `poblacional.py` | Óptimo poblacional, n = 46 | `poblacional.txt` |
| `montecarlo.py` | Monte Carlo con todas las aristas | `montecarlo_prop1_jalan.csv` |
| `simulacion_ocde.py <ruta>` | Diseño OCDE, dos réplicas | `bootstrap_oecd_design_sdp_vs_mle.csv` |
| `deteccion.py <ruta>` | Detección de fuente | `source_detection_oecd_recheck.csv` |

`modelo.py`, `estimadores.py` y `material.py` son los módulos comunes.

Dos convenciones de las cifras:

- La log-verosimilitud omite −(N/2)·ln 2π (N = 50.715);
  `log_verosimilitud(..., constante=True)` lo incluye. Las diferencias entre
  matrices Σ no cambian.
- El «objetivo (i<j)» suma cada par una vez: es la mitad del objetivo de la
  Proposición 1.

La log-verosimilitud en el óptimo de la Proposición 1 no es una cifra estable:
ese óptimo tiene valores propios casi nulos y el valor cambia con la
formulación ([salida](resultados/sensibilidad.txt)).
