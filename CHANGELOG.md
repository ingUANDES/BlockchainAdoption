# Changelog

Registro de hitos de la línea de investigación en redes financieras duales
(Jalan & Chakrabarti → Venegas → Caballero). Formato libre, orden cronológico
inverso; cada entrada referencia el/los commit(s) correspondientes de este
repositorio.

## [No publicado] — Artículo A

### Agregado
- 2026-12-21 · Cálculos del Artículo A como scripts con pruebas en [`code/articuloA/`](code/articuloA/README.md), issue #10 (commit 441a616).
- 2026-12-21 · Artículo A: lema de verosimilitud de la red bajo el Supuesto 1 de Jalan et alii (2024), con el jacobiano que la Proposición 1 omite y la respuesta a la lectura de estimación conjunta de (M, Σ), más su verificación simbólica para n = 2 y 3. Ver [`lema_verosimilitud.tex`](paper/articuloA/secciones/lema_verosimilitud.tex) y [`lema_verosimilitud_sympy.py`](code/articuloA/lema_verosimilitud_sympy.py) (commit `f443c3e`, issue #11).

## [No publicado] — Memoria de Eduardo Caballero, segundo semestre 2026

### Cambiado
- 2026-12-26 · Caballero: nuevo Anexo A.4 con la tasa cobrada a la empresa ponderada por monto para 2019 a 2024 (Tabla A.4), párrafo en la Sección 3.7.1 sobre por qué las tasas del modelo son anuales, y el Capítulo 5 compara la tasa de mercado de 2022 con la del programa del mismo año. La Sección 1.6 nombra el nuevo anexo. Ver `docs/MemoriasTesis/Caballero/attachments/anexo_a.tex`, `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`, `docs/MemoriasTesis/Caballero/chapters/chapter03.tex` y `docs/MemoriasTesis/Caballero/chapters/chapter05.tex`.
- 2026-12-26 · Caballero: los capítulos 2 a 5 y el Anexo dividen las oraciones de más de 47 palabras, corrigen la puntuación de «es decir» y «Por lo tanto», usan la sigla IFNB tras su definición y unifican «periodo» sin tilde, sin cambiar cifras ni afirmaciones. Ver `docs/MemoriasTesis/Caballero/chapters/` y `docs/MemoriasTesis/Caballero/attachments/anexo_a.tex`.
- 2026-12-26 · Caballero: el Capítulo 2 corrige lo que se atribuye a Jalan sobre aristas prohibidas (Observación 3) y sobre la red de la OCDE, divide seis oraciones largas y corrige la puntuación de «es decir», y doce decimales en modo matemático dejan de mostrar un espacio tras la coma en los capítulos 2 a 4 y el Anexo. Ver `docs/MemoriasTesis/Caballero/chapters/` y `docs/MemoriasTesis/Caballero/attachments/anexo_a.tex`.
- 2026-12-26 · Caballero: el Capítulo 1 divide seis oraciones largas, corrige la puntuación de dos incisos y de «es decir», y usa la sigla IFNB en la Sección 1.1. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-26 · Caballero: la primera oración del Capítulo 1 se divide en dos, la definición de la intermediación no bancaria y su escala. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-26 · Caballero: el resumen ajusta su registro formal sin pasar de una página, y la Sección 3.7.1 agrega que, ponderada por operaciones, la tasa de los intermediarios es 33,9% y que para la microempresa la tasa relevante está en el extremo superior del intervalo. Ver `docs/MemoriasTesis/Caballero/Caballero.tex` y `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-26 · Caballero: el resumen se acorta dos líneas para caber en una página con Times New Roman, y los índices de figuras y de tablas dejan de listar las figuras y tablas de los anexos. Ver `docs/MemoriasTesis/Caballero/Caballero.tex` y `docs/MemoriasTesis/Caballero/core/primeras_paginas.tex`.
- 2026-12-24 · Caballero: el resumen se reescribe para que cada concepto se explique antes de usarse (mandato de segundo piso, resultado de Venegas y fricción de acceso), y la Sección 3.4 separa dos citas que aparecían pegadas. Ver `docs/MemoriasTesis/Caballero/Caballero.tex` y `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-24 · Caballero: el Cierre del Capítulo 5 agrega que el signo de la recuperación es firme y su nivel condicional, y la página de Agradecimientos imprime su texto definitivo. Ver `docs/MemoriasTesis/Caballero/chapters/chapter05.tex`, `docs/MemoriasTesis/Caballero/Caballero.tex` y `docs/MemoriasTesis/Caballero/core/primeras_paginas.tex`.
- 2026-12-24 · Caballero: la Sección 2.4.1 cita la Ecuación 3.18 de Venegas para el problema de cada agente, κ queda en puntos porcentuales en todo el Capítulo 3, se precisan dos frases del Capítulo 2 y "red Tradicional" y "red Alternativa" van con mayúscula en todo el documento. Ver `docs/MemoriasTesis/Caballero/chapters/`.
- 2026-12-23 · Caballero: revisión de coherencia de toda la memoria. Corrige los porcentajes de 2021 de la Tabla 3.7 (el Informe Público 2021 imprime cifras que suman 99 %; se calculan con sus montos), el total de 2021 de la Tabla 3.5, la nota de la Tabla 3.9 y la diferencia de la Tabla 3.1; unifica la invariancia exacta a las tasas, la orientación de M, el cálculo del punto estable con el Algoritmo 1, los tipos de intermediario (Figura 3.1 redibujada) y los nombres de los dos motivos del mandato; agrega las fichas de monitoreo de DIPRES 2019-2024 y la colección de Cuentas Públicas a la bibliografía y completa el Anexo B; reescribe frases vagas. Ver `docs/MemoriasTesis/Caballero/`.
- 2026-12-23 · Caballero: la Sección 3.5 agrega la Tabla 3.5 con el crédito del programa por intermediario de 2018 a 2024, tomada de los Informes Públicos de CORFO, y un párrafo que la comenta. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-23 · Caballero: la Sección 3.5 da las tres razones para el intermediario agregado en orden identificación, tasas y operaciones; sale la razón de que las fuentes solo publican el agregado. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-22 · Caballero: el cap. 2 (2.4.9) define el bienestar como la utilidad total del sistema, la suma de las utilidades g_i en el punto estable, como en Venegas. Ver `docs/MemoriasTesis/Caballero/chapters/chapter02.tex`.
- 2026-12-22 · Caballero: el cap. 3 agrega la tasa máxima convencional de 2021 como referencia para el piso de la ganancia g de la MiPyME (punto 10 del correo del profesor), y el cap. 5 agrega la separación por intermediario como quinto punto del trabajo futuro (5.4.1). Tres entradas nuevas en `referencias.bib`. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex` y `chapter05.tex`.
- 2026-12-22 · Caballero: la Figura 3.3 de saldos y la Tabla 3.4 de flujos dicen en su título que están en miles de millones de pesos. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-22 · Caballero: el cap. 2 ya no llama «de máxima verosimilitud» al estimador de la Proposición 1 de Jalan; dice que lo proponen en esa proposición. Ver `docs/MemoriasTesis/Caballero/chapters/chapter02.tex`.
- 2026-12-22 · Caballero: aclaraciones 5, 11 y 12 del correo del profesor: qué mide Σ y cómo se concilia con la Proposición 1 (cap. 2), el paso de la ELE-5 a λ_A en seis pasos con unidades (cap. 3) y la justificación de los rangos de la sensibilidad de Σ (cap. 4). Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-22 · Caballero: correcciones 1 a 4 del correo del profesor: la red de Fama-French de Jalan es simulada (cap. 2); se retira la comparación de las 96 muestras con la cota del Teorema 5 y el argumento del espectro de la OCDE contra la identidad (caps. 3 y 4); se declara que la posición propia se excluye al estimar y se incluye al predecir, sin efecto sobre las cifras (cap. 3). Ver `docs/MemoriasTesis/Caballero/chapters/chapter04.tex`.
- 2026-12-22 · Caballero: la Sección 3.5 explica por qué no se modela a Fondo Esperanza solo, con su participación de 73,6 % del crédito en 2020 y 39,3 % en 2021 (punto 7 del correo del profesor). Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-21 · Caballero: revisión de remisiones en todo el documento: el cap. 5 ya no cita un cambio de la tasa «de un orden de magnitud», las remisiones al anexo dicen «Anexo» y no «Sección», el algoritmo del cap. 2 se numera «Algoritmo 1» y no «2.4.1». Ver `docs/MemoriasTesis/Caballero/chapters/chapter05.tex` y `docs/MemoriasTesis/Caballero/core/preambulo.tex`.
- 2026-12-21 · Caballero: se quita la única subsubsección del documento (3.3.2.1); su texto queda dentro de la Sección 3.3.2 y el cap. 5 cita esa sección. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-21 · Caballero: cap. 5, revisión de tono: «remueve» pasa a «elimina», «más cuesta» a «cuesta más», 2k+1 pasa a 2q+1 como en el cap. 3, oraciones largas divididas; se quitan el hallazgo del error de transcripción y la cautela de la referencia de factoring de DIPRES, cuyas fuentes ya no están en la memoria. Ver `docs/MemoriasTesis/Caballero/chapters/chapter05.tex`.
- 2026-12-21 · Caballero: cap. 4, segunda revisión: se quitan la columna de umbrales de la tabla por tramo, el rango efectivo de la matriz de la OCDE, la ganancia de volumen y el detalle numérico del barrido dual de Venegas; las condiciones de cada tabla pasan al párrafo que la presenta. Ver `docs/MemoriasTesis/Caballero/chapters/chapter04.tex`.
- 2026-12-21 · Caballero: cap. 4, revisión de tono: títulos 4.3.1 y 4.3.2 sin forma de pregunta, se quita la frase sobre un cambio de r_s «de un orden de magnitud» que ya no tenía respaldo, párrafo del costo del mandato dividido, «shock» pasa a «perturbación», porcentajes del texto en un solo formato. Ver `docs/MemoriasTesis/Caballero/chapters/chapter04.tex`.
- 2026-12-21 · Caballero: cap. 3, segunda revisión de tono: nueve oraciones largas divididas, «prestar directo» pasa a «prestar directamente», «remueve» a «elimina» y otras expresiones coloquiales corregidas. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-21 · Caballero: el anexo se titula solo «Anexos», sin la etiqueta «Anexo A», porque hay uno solo; se repone «\$9.400 millones» en el cap. 3. Ver `docs/MemoriasTesis/Caballero/attachments/anexo_a.tex`.
- 2026-12-21 · Caballero: Anexo A sin el error de transcripción (A.5.5), el detalle de las 800 rondas y los puntos de masa de la ELE-7; H_i del anexo alineada con la notación del cap. 2. Cap. 3, revisión de tono: títulos sin forma de pregunta, d y no λ_A en el rango 0,128–0,403, DIPRES y CMF definidas una sola vez, repeticiones quitadas, sin mención a versiones anteriores del trabajo. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-21 · Caballero: se quita del Anexo A la fila de la ficha de Monitoreo 2021 de DIPRES (diferencial respecto de la tasa de referencia de mercado), que no alimentaba la ejecución. Ver `docs/MemoriasTesis/Caballero/attachments/anexo_a.tex`.
- 2026-12-21 · Caballero: siglas definidas en su primer uso (resumen y cuerpo): CORFO, MiPyME, DIPRES, CMF, IFNB, ELE-7, ELE-5, OCDE, IVA; USD y US$ escritos como dólares estadounidenses; «MiPyMEs» pasa a «MiPyME» (las siglas no llevan plural); se quita ACHEF/EFA del Anexo. Cap. 2, tercera revisión: 14 oraciones largas divididas. Ver `docs/MemoriasTesis/Caballero/chapters/chapter02.tex`.
- 2026-12-21 · Caballero: cap. 2, segunda revisión según la rúbrica de escritura (registro formal, tercera persona, oraciones con verbo). Los ítems de parámetros llevan verbo; «shock», «congelado», «dispararse», «importan», «dice que» y «sirve para» reemplazados por formas académicas. Ver `docs/MemoriasTesis/Caballero/chapters/chapter02.tex`.
- 2026-12-21 · Caballero: cap. 2 con revisión de tono (16 frases; se quita la repetición del ejemplo de dos firmas entre el texto y la explicación de la Figura 2.1; sin paréntesis de referencia a capítulos) y el panel (a) de la Figura 2.1 ya no recorta su título, la etiqueta $x_2^*$ ni la nota. Ver `docs/MemoriasTesis/Caballero/chapters/chapter02.tex`.
- 2026-12-21 · Caballero: la pregunta general del cap. 1 se acorta y va en texto normal, sin cursiva ni recuadro. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-21 · Caballero: la apertura del cap. 1 vuelve a los cuatro párrafos originales (FSB, Venegas, programa, datos) más una frase que anuncia el resto; Relevancia y Pertinencia pasan a ser las secciones 1.1 y 1.2. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-21 · Caballero: cap. 1 abre con una introducción antes de 1.1 (motivación, pregunta, modelo de Venegas, programa como caso y orden del capítulo); los antecedentes dejan de repetirla. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-21 · Caballero: el gráfico comparte numeración con las figuras (Gráfico 4.3) y aparece en el índice de figuras, sin índice propio. Cap. 1 con primera revisión de tono (14 frases). Ver `docs/MemoriasTesis/Caballero/core/preambulo.tex` y `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-21 · Caballero: observaciones del centro de escritura. Resumen reestructurado (tema, meta y objetivo, marco teórico, metodología, resultados, conclusión principal); cap. 1 reordenado (antecedentes con relevancia y pertinencia, alcances con metodología, pregunta general y tres específicas, objetivos, estructura); párrafo introductorio en la Sección 3.6; 40 frases más en tono formal y «corrida» reemplazada por «ejecución»; los anexos se titulan «Anexo». Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-21 · Caballero: formato del centro de escritura. Títulos breves en tablas y figuras con la explicación movida al texto; fuente centrada y aparte con el macro `\fuente`; la Figura 4.3 pasa a Gráfico 4.1 con su propio índice; anexos en página nueva y solo «Anexos» en el índice general. Ver `docs/MemoriasTesis/Caballero/core/preambulo.tex` y `code/caballero/caballero_figuras_tikz.py`.
- 2026-12-21 · Caballero: cap. 3, λ_A corregido a 0,0874 (central) y 0,1326 (alto), recalculado con κ = (23,35 + 9,56)/(4 · 25,0) = 0,3291 sin redondear; antes decía 0,0873 y 0,1324. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-20 · Caballero: cap. 5 sin la subsección «Para quien quiera cerrar la brecha de datos» (recomendación de solicitar los registros por operación). Ver `docs/MemoriasTesis/Caballero/chapters/chapter05.tex`.
- 2026-12-20 · Caballero: el documento deja de orientarse a recomendaciones de política pública. Cap. 5: la subsección «Para la discusión de política» pasa a «Para la lectura de los resultados» (dos precauciones de lectura; se quita la recomendación sobre motivo operativo y de riesgo); se quitan las «lecturas de política» de 5.1.3 y 5.2; el escenario es una «decisión administrativa de CORFO». Caps. 3 y 4 sin la palabra «política». Ver `docs/MemoriasTesis/Caballero/chapters/chapter05.tex`.
- 2026-12-20 · Caballero: el número de intermediarios de la Tabla de rango pasa de $k$ a $q$ (déficit $2q+1$), para no confundirlo con el costo de riesgo κ de la fricción de acceso. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-20 · Caballero: bibliografía revisada. Kane (1977) con páginas 55–69; Makarov sin número repetido; Gorton y Metrick 2010(2); Nakamoto con URL; reglamento CORFO como «s.f.» sin advertencia de biber; notas de trabajo quitadas de las entradas; fechas de consulta en formato «consultado el … de …»; 16 entradas no citadas eliminadas del .bib. Ver `docs/MemoriasTesis/Caballero/referencias.bib` y `docs/MemoriasTesis/Caballero/core/preambulo.tex`.
- 2026-12-20 · Caballero: cap. 2 sin la frase sobre la ronda 20, que no tenía fuente en el documento.
- 2026-12-20 · Caballero: revisión cruzada entre capítulos. Cap. 4 ya no dice que las matrices de sensibilidad (70,1 y 71,5 %) caen dentro del recorrido 71,9–73,5 %; cap. 3 «54 % de la cartera vencida» en vez «de los créditos»; cap. 5 define la heterogeneidad como en el cap. 1 (riesgo y aversión, no creencias).
- 2026-12-20 · Caballero: la pregunta de investigación se divide en tres, una por objetivo específico, a pedido del profesor guía (reunión del 17-dic). Cap. 5 responde «Primera/Segunda/Tercera pregunta»; referencias en caps. 1, 3 y 5 en plural. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-20 · Caballero: resumen en tono formal e impersonal, sin cambios de contenido. Ver `docs/MemoriasTesis/Caballero/Caballero.tex`.
- 2026-12-20 · Caballero: cap. 1 cita el informe del FSB de 2025 (USD 256,8 billones y 51,0 % a fines de 2024, p. 1 y 6) en lugar del de 2024. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex` y `docs/MemoriasTesis/Caballero/referencias.bib`.
- 2026-12-20 · Caballero: cap. 1, segunda revisión. Cifra del FSB verificada (USD 238,8 billones, 49,1 %, cierre 2023, p. 1 y 7) y fechada; NBFI ya no se equipara a shadow banking; «restricción regulatoria» pasa a «restricción de acceso»; heterogeneidad definida como γ y Σ distintos. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-20 · Caballero: cap. 1 en tono formal e impersonal. La estructura del documento ya no menciona la sección de alcance que se sacó del cap. 4 y suma el anexo de la ELE-7; la versión homogénea se define como γ = 1 y Σ común; la verificación del código «acota» y no «descarta» el error de implementación. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-20 · Caballero: cap. 5, segunda revisión. El reparto entre agentes se atribuye a Venegas (ya no remite a cifras que el cap. 4 dejó de reportar); se quitan dos párrafos de 5.2 que repetían 5.1; el pie de la Figura 5.1 no repite el texto; la «historia del programa» pasa a «historia de CORFO»; la empresa racionada se presenta como inferencia; recomendación de política 1 reescrita. Ver `docs/MemoriasTesis/Caballero/chapters/chapter05.tex`.
- 2026-12-20 · Caballero: cap. 5 en tono formal e impersonal (35 frases; títulos de párrafo como afirmaciones; el cierre ya no dice que la recuperación depende de la escala del riesgo, en línea con la Sección 4.1; la recomendación sobre la métrica cita la Tabla de τ y no el código). Ver `docs/MemoriasTesis/Caballero/chapters/chapter05.tex`.
- 2026-12-20 · Caballero: cap. 2, segunda revisión. Detección de la fuente alineada con la Sección 4.2 (ya no dice que «falla incluso en condiciones favorables»); segundo objetivo alineado con el cap. 1; «calibración» reemplazada por estimación o aplicación; Proposición 1 remite a la Sección 3 que explica por qué no se aplica; 20 frases más en tono impersonal. Ver `docs/MemoriasTesis/Caballero/chapters/chapter02.tex`.
- 2026-12-20 · Caballero: cap. 2 en tono formal e impersonal (40 frases; sin «conviene», «a saber», «justamente», «precisamente», «benchmark»; títulos de párrafo como afirmaciones). Ver `docs/MemoriasTesis/Caballero/chapters/chapter02.tex`.
- 2026-12-20 · Caballero: cap. 3 en tono formal e impersonal (unas 70 frases; sin «conviene», «corresponde ser explícito», «hubo que», «a saber», «justamente», «sobre la mesa»; títulos de párrafo como afirmaciones). La introducción deja de anunciar la comparación con las dos referencias, que salió del capítulo el 18-dic. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-20 · Caballero: cap. 4 en tono formal e impersonal (introducción reescrita, sin «conviene», «corresponde», «resta», «dicho de otro modo», «sobre la mesa»). Sale la Sección 4.4, cuyo contenido ya está en el cap. 3 y en las recomendaciones del cap. 5; la referencia del cap. 3 apunta ahora a `c5:preguntas`. Ver `docs/MemoriasTesis/Caballero/chapters/chapter04.tex`.
- 2026-12-20 · Caballero: 4.2 atribuye los dos hallazgos a Jalan et al. (2024); se corrigen las cuotas de los primeros valores propios (72,1 % y 89,0 %, antes 73,5 % y 90,7 %), recalculadas sobre su matriz y marcadas como cálculo propio; la segunda lectura queda en dos frases que remiten a las limitaciones del cap. 3. Ver `docs/MemoriasTesis/Caballero/chapters/chapter04.tex`.
- 2026-12-20 · Caballero: sale del cap. 4 el contraste de tasas con banca en línea en la ELE-5 (814 créditos e intervalos de confianza), agregado el 12-dic en 0a162e1; queda una frase que mantiene $\tau = 0$ como supuesto conservador. La función `regresion_ele5` sigue en [`caballero_tau.py`](code/caballero/caballero_tau.py). Ver `docs/MemoriasTesis/Caballero/chapters/chapter04.tex`.
- 2026-12-20 · Caballero: la Figura 4.1 pasa a dos paneles lado a lado y ocupa media página; la Tabla 4.3 va después del párrafo que la comenta, de modo que figura y tabla ya no quedan juntas. Cambio hecho en [`caballero_figuras_tikz.py`](code/caballero/caballero_figuras_tikz.py), que además cita con `\textcite`. Ver `docs/MemoriasTesis/Caballero/fig_contrafactual_curvas.tex` y `chapters/chapter04.tex`.
- 2026-12-20 · Caballero: citas y bibliografía en estilo Harvard, como exige la rúbrica de escritura (criterio «Referencias»). Se reemplaza newapa por biblatex con biber (`authoryear-comp`, «y» entre dos autores, «et al.» desde tres, «Autor, año», años de un mismo autor agrupados, volumen(número), DOI en vez de URL). `\citeA` pasa a `\textcite` y `\cite` a `\parencite` en todo el documento. Ver `docs/MemoriasTesis/Caballero/core/preambulo.tex`.
- 2026-12-20 · Caballero: fuentes de tablas y figuras en formato autor-año. «Elaboración propia» sola queda para resultados del código propio y diagramas propios; lo que usa datos o resultados de otros dice «Elaboración propia a partir de» con su cita (Venegas, Jalan, Informes Públicos de CORFO, ELE-5, CMF, Ley 20.416, PCR del BID). Caps. 2 a 5, anexo A y `fig_recuperacion_friccion.tex`.
- 2026-12-20 · Caballero: cap. 4 recortado (de 107 a 103 páginas en total). Salen las ecuaciones del costo en forma cerrada, la tabla de traza uno, la tabla de seis escenarios de Venegas y párrafos repetidos de 4.2 y 4.3; se corrigen frases que decían que la recuperación depende de la escala de $\Sigma$. La fórmula $W_{23} = (r_s+g)/(4\kappa)$ queda escrita en el párrafo de $\kappa$ del cap. 3. Ver `docs/MemoriasTesis/Caballero/chapters/chapter04.tex`.
- 2026-12-20 · Caballero: cifras del cap. 4 cotejadas contra una nueva corrida de [`caballero_corrida_contrafactual.py`](code/caballero/caballero_corrida_contrafactual.py) y `caballero_tau.tabla_tau_tramos`; se corrigen cinco redondeos (τ Micro 1,40 y Mediana 0,36; umbral equicorrelada −0,619; sensibilidad 39,7, 72,0 y 0,813). Las fuentes de las tablas de los caps. 3 y 4 dicen ahora «Elaboración propia».
- 2026-12-19 · Caballero: el cap. 2 sitúa a Jalan et al. frente a la literatura clásica de redes financieras (Eisenberg y Noe 2001, Elliott et al. 2014, Acemoglu et al. 2015, Glasserman y Young 2016) y de efectos de red (Katz y Shapiro 1985, Arthur 1989), como hace Venegas en su cap. 2; DOI verificados y entrada de Arthur corregida en `referencias.bib`. Ver `docs/MemoriasTesis/Caballero/chapters/chapter02.tex` (2.1 y 2.2).
- 2026-12-19 · Caballero: párrafo sobre la ausencia de una medición publicada de $g$ (DIPRES 2019, PCR del BID 2022, Henríquez 2009), tras las cotas de $g$ en el cap. 3, con tres entradas nuevas en `referencias.bib`. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-19 · Caballero: `fig_jalan_ocde_resultados.png` se reemplaza por la salida de [`caballero_figura_ocde.py`](code/caballero/caballero_figura_ocde.py) corrida sobre el material suplementario de Jalan et al. (2024). Mismos datos y cifras (valor propio mayor 0,2748, menor 6,5e-5, acierto 0,824 y 0,974 con m = 96); sólo cambia el tipo de letra.
- 2026-12-19 · Caballero: el cap. 1 deja de decir que el modelo se calibra (objetivos, alcance y etapas) y dice que se corre con datos y supuestos. Ver `docs/MemoriasTesis/Caballero/chapters/chapter01.tex`.
- 2026-12-19 · Caballero: el cap. 3 explica por qué la Proposición 1 no se corre como estimador de $\Sigma$ completa (rango 3 de 6, Supuesto 1 y que los $\Delta W$ son diferencias de saldos) y para qué sí se usa; se corrige la frase que decía que la escala de $\Sigma$ mueve la recuperación. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex` (suficiencia del panel y `c3:sigma-calibracion`).
- 2026-12-19 · Caballero: se versiona el productor de `fig_jalan_ocde_resultados.png`, recuperado del registro de código de Claude Science del 08-10-2026; lee el material suplementario de Jalan et al. (2024), que no se versiona. Ver [`caballero_figura_ocde.py`](code/caballero/caballero_figura_ocde.py) y el inventario de figuras del `README.md`.
- 2026-12-19 · Caballero: se borra un "3" suelto que quedó en el resumen tras una edición en Overleaf. Ver `docs/MemoriasTesis/Caballero/Caballero.tex`.
- 2026-12-19 · Caballero: la rejilla de supuestos (antes Tabla 3.7, ahora 3.11) muestra $\lambda_A = d\,\kappa$ con $d$ y los valores de $\lambda_A$ (0,0421 a 0,1324), y su nota explica que el cap. 4 usa $\kappa = 1$. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex` (`tab:rejilla-supuestos`).
- 2026-12-19 · Caballero: nueva subsección "El programa en cifras" en el cap. 3 con estadística descriptiva de 2021 del Informe Público 2021 (pp. 3, 10–11, 23, 28–29) y del Informe Público 2020 (p. 3). Cuatro tablas: empresas por tamaño, saldo por producto y tamaño, crédito por intermediario y préstamos de CORFO por tipo de institución. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex` (sección `c3:cifras-programa`).
- 2026-12-18 · Caballero: $\kappa$ se calibra con el saldo de crédito al 31-12-2021 a microempresas (25,0 miles de millones, Informe Público 2021, p. 23) y no con el total de productos y tamaños (117,6). $\kappa = 0{,}329$ y $\lambda_A$ de 0,0421 a 0,1324; recuperación y costo sin cambios. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-18 · Caballero: se eliminan del cap. 3 las secciones del caso OCDE, del ejercicio numérico de Venegas y de la comparación metodológica con ambos, que repetían el cap. 2 y el cap. 4. Lo que sólo estaba ahí pasa al cap. 2 (volumen y revisión del material de la OCDE, regularización, usos de $\Sigma$ estimada, correlación 0,99 del cuarto agente, rango de $\tau$ y $\lambda_A$, seis escenarios, dirección de uso y control de calidad) y el argumento sobre el Supuesto 1 pasa a la suficiencia del panel. El cap. 3 baja de unas 39 a unas 30 páginas.
- 2026-12-18 · Caballero: se eliminan `Diapositivas.tex` y `references.bib`, la presentación de los Hitos 1 y 2 y su bibliografía, que duplicaba a `referencias.bib`. Quedan en el historial del repositorio.
- 2026-12-18 · Caballero: la elección de la microempresa se justifica también con 2021 (95,6 % de las empresas beneficiarias, 69,6 % de las operaciones y 21,0 % del monto, Informe Público 2021, p. 3); las cifras de participación quedan sólo en la sección de $r_s$ y las demás la enlazan. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex`.
- 2026-12-18 · Caballero: correcciones de forma pedidas por el profesor. Cita del Informe Público 2020 en los tramos (cap. 4), "Informe técnico" en `newapa.bst`, espacio bajo el título de la Tabla 3.5, número de pruebas (88) en el cap. 3, `README.md` y `code/caballero/entorno.txt`, y bibliografía (Buchak 60 % y 30 %, autores de Demirgüç-Kunt et al. y de Gorton y Metrick, páginas de Caillaud y Jullien, se retira la cita a Auer et al.).
- 2026-12-18 · Caballero: se justifica el agente representativo (IFNB agregado; la MiPyME es una microempresa) y los tramos Pequeña y Mediana pasan a ser sensibilidad de $d$. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex` (Por qué la red de tres agentes) y `chapter04.tex` (tramos).
- 2026-12-18 · Caballero: la fricción de acceso se mide en unidades del costo de riesgo, $\lambda_A = d\,\kappa$ con $\kappa = \gamma\sigma^2$ calibrado con el saldo IFNB–MiPyME de 2021; la proporción $d$ de la ELE-5 se justifica con un conjunto de microempresas que recupera $1-d$. La escala de $\Sigma$ deja de afectar la recuperación. Ver `docs/MemoriasTesis/Caballero/chapters/chapter03.tex` (sección del supuesto de $\lambda_A$) y `chapter04.tex` (escala de $\Sigma$).
- 2026-12-18 · Caballero: $r_w$ pasa a ser sólo la tasa de crédito de DIPRES, 4,23 % (4,73 % es la de factoring y $r_s$ es de crédito). La rejilla baja de 72 a 36 combinaciones; costo y recuperación no cambian. Ver `code/caballero/caballero_caso_chileno.py` y la Sección 3 de la memoria.
- 2026-12-16. Ecuación `eq:residuo-cadena` del 3.10.2 escrita con la notación ya definida
  ($\Delta W_{12}$, $\Delta W_{23}$ y las entradas de $\Sigma\,\Delta W + \Delta W\,\Sigma$) en lugar
  de las letras $a$, $b$ y $R$ ([chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex)).
- 2026-12-15. Eliminada la subsección 3.10.4, «Relación con el algoritmo de negociaciones y el
  Teorema 4» (observación B6), de [chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex).
- 2026-12-14. Observaciones A4 y A5. Título nuevo en [Caballero.tex](docs/MemoriasTesis/Caballero/Caballero.tex)
  y portada ajustada al largo del título en
  [primeras_paginas.tex](docs/MemoriasTesis/Caballero/core/primeras_paginas.tex). Una sola pregunta de
  investigación, objetivo general y tres objetivos específicos en
  [chapter01.tex](docs/MemoriasTesis/Caballero/chapters/chapter01.tex); la Sección 5.1 de
  [chapter05.tex](docs/MemoriasTesis/Caballero/chapters/chapter05.tex) responde la pregunta por objetivo
  con el texto existente reordenado; referencias a los objetivos corregidas en los capítulos 2, 3 y 4.
- 2026-12-14. Observación A7: el margen de intermediación se declara transferencia y no fuente del
  bienestar, en el 3.9.3 de [chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex) y el
  5.3 de [chapter05.tex](docs/MemoriasTesis/Caballero/chapters/chapter05.tex).
- 2026-12-14. Observaciones A8 y A6. La identidad de $\Sigma$ se presenta como supuesto que las
  series no contradicen ni confirman (resumen, tabla de supuestos y 3.9.4). Se retira la
  especificación con banco y su contraste con la ELE-7 (Sección 4.4, anexo A.6 y menciones en los
  capítulos 1, 3, 4 y 5); el 3.7 conserva el argumento estructural de por qué esa red no reproduce
  el mecanismo. Alcances ajustado a lo que el trabajo contrasta
  ([chapter01.tex](docs/MemoriasTesis/Caballero/chapters/chapter01.tex)).
- 2026-12-14. Observación A1 (identificabilidad con la traza): se mantiene la conclusión de que las
  varianzas no se identifican; solo se corrige el criterio de identificación y la razón de por
  qué la traza no cierra la brecha, en la Sección `c3:identificabilidad` de
  [chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex).
- 2026-12-14. El 50 % del costo del mandato como identidad del cierre (observación C1): derivación
  en forma cerrada con $\Sigma = \sigma^2 I$ (ecuaciones `eq:costo-cerrado` y `eq:costo-mitad`) al
  inicio del 4.1.1 de [chapter04.tex](docs/MemoriasTesis/Caballero/chapters/chapter04.tex), la
  sensibilidad a $\Sigma$ (39,3 a 57,5 %) como resultado, y la coincidencia con el 50,8 % de
  Venegas declarada casual en el 4.3, el 5.1 de
  [chapter05.tex](docs/MemoriasTesis/Caballero/chapters/chapter05.tex) y el resumen de
  [Caballero.tex](docs/MemoriasTesis/Caballero/Caballero.tex). Prueba de la forma cerrada en
  [test_caballero_contrafactual.py](code/caballero/test_caballero_contrafactual.py).
- 2026-12-14. Escala de $\Sigma$ frente a la fricción (observación C2): la fracción recuperada
  depende de $\lambda_A$ relativa a la varianza, y la escala de $\Sigma$ es una convención. Nuevo
  bloque 1d en [caballero_corrida_contrafactual.py](code/caballero/caballero_corrida_contrafactual.py)
  con la identidad y su versión de traza uno, y dos pruebas en
  [test_caballero_contrafactual.py](code/caballero/test_caballero_contrafactual.py). Nueva tabla
  `tab:escala-sigma` y párrafo `c4:escala-sigma` en
  [chapter04.tex](docs/MemoriasTesis/Caballero/chapters/chapter04.tex): lo robusto es la dirección
  del efecto y el orden entre tramos, no el nivel (73,5 % con la identidad, 20,4 % con traza uno).
  Corregidas las frases sobre la traza en
  [chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex), nueva limitación en 3.13, y
  resumen y [chapter05.tex](docs/MemoriasTesis/Caballero/chapters/chapter05.tex) reescritos en ese
  sentido.
- 2026-12-14. Corregido el reparto entre redes (observaciones A2 y A3 de la revisión de
  diciembre): `resolver_acoplamiento` reparte ahora con el riesgo cobrado sobre el tamaño total,
  la misma contabilidad con que se mide el bienestar, y la versión anterior queda como
  `resolver_acoplamiento_riesgo_separado`, solo para el diagnóstico de la fuente
  ([caballero_dual.py](code/caballero/caballero_dual.py)). Con eso solo migra el contrato
  prohibido y la recuperación central pasa de 68,3 a 73,5 % (87,2 y 59,7 % en los extremos del
  tramo Micro); la fricción de equilibrio pasa a 1,000 con la identidad. Regenerados
  [caballero_contrafactual_resultados.csv](code/caballero/caballero_contrafactual_resultados.csv)
  y las figuras TikZ; pruebas actualizadas en
  [test_caballero_contrafactual.py](code/caballero/test_caballero_contrafactual.py) y
  [test_caballero_dual.py](code/caballero/test_caballero_dual.py). Cifras y explicación del
  reparto actualizadas en el resumen y los capítulos 3, 4 y 5; la columna de adopción de la
  tabla `tab:sensibilidad-sigma13` se retira y la de `tab:reproduccion-dual` declara su criterio.
- 2026-12-14. La Sección 2.4.11 enumera ahora las cinco limitaciones que Venegas declara en su
  capítulo 5, y el Alcance y el 3.2 quedan alineados con eso y con la calibración de $\Sigma$
  ([chapter01.tex](docs/MemoriasTesis/Caballero/chapters/chapter01.tex),
  [chapter02.tex](docs/MemoriasTesis/Caballero/chapters/chapter02.tex),
  [chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex)). Sale «exposición» del
  [anexo A](docs/MemoriasTesis/Caballero/attachments/anexo_a.tex). URL y título oficial del Informe
  Público 2020 en [referencias.bib](docs/MemoriasTesis/Caballero/referencias.bib).
- 2026-12-13. Caso base de $\Sigma$ pasa a la identidad, con la equicorrelada y la de ciclo como
  sensibilidad. Nueva calibración por la vía de los retornos y la de los contratos en
  [caballero_calibracion_sigma.py](code/caballero/caballero_calibracion_sigma.py), con datos en
  [caballero_sigma_cmf_mensual.csv](code/caballero/caballero_sigma_cmf_mensual.csv) y
  [caballero_sigma_corfo_anual.csv](code/caballero/caballero_sigma_corfo_anual.csv), y texto en
  la nueva Sección `c3:sigma-calibracion` de
  [chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex). Rejilla de 72
  combinaciones, umbrales de signo a ambos lados, tramo Grande eliminado, $\tau$ compensador por
  tramo en % anual y nueva Sección `c4:sensibilidad-sigma` en
  [chapter04.tex](docs/MemoriasTesis/Caballero/chapters/chapter04.tex). Limitaciones (3.13)
  reescritas con tres puntos. Cifras actualizadas en
  [chapter05.tex](docs/MemoriasTesis/Caballero/chapters/chapter05.tex) y el resumen de
  [Caballero.tex](docs/MemoriasTesis/Caballero/Caballero.tex). Código en
  [caballero_contrafactual_mandato.py](code/caballero/caballero_contrafactual_mandato.py),
  [caballero_corrida_contrafactual.py](code/caballero/caballero_corrida_contrafactual.py),
  [caballero_tau.py](code/caballero/caballero_tau.py) y
  [caballero_figuras_tikz.py](code/caballero/caballero_figuras_tikz.py).
- 2026-12-12. Errores de compilación en Overleaf corregidos. Se carga `\usetikzlibrary{babel}` para que
  babel spanish no rompa las flechas de tikz en el Capítulo 2, y la nueva columna `L` alinea a la
  izquierda el texto de las tablas ([preambulo.tex](docs/MemoriasTesis/Caballero/core/preambulo.tex)).
  Tabla 3.7 sin espacios estirados y con su nota dentro de la tabla, y tres cajas desbordadas
  corregidas en el Capítulo 4 y el Anexo A, donde además $w_i^*$ pasa a "tamaño total".
- 2026-12-12. Panel del programa medido como saldo al 31 de diciembre en la Figura 3.3
  ([chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex#L583)), con los flujos
  en la nueva Tabla `tab:panel-flujos`. Quedan 15 de 24 celdas y seis diferencias 2018–2024,
  cifras actualizadas en 3.8.5, 3.8.6, 3.10.1, 3.12, el Capítulo 4 y el Capítulo 5.
- 2026-12-12. Cambios aprobados en 3.10 a 3.12 de
  [chapter03.tex](docs/MemoriasTesis/Caballero/chapters/chapter03.tex): explicación del residuo,
  numeración CORFO (1), IFNB (2) y MiPyME (3), origen de la Tabla 3.7, matrices $M$ y $\Sigma$
  como ecuaciones en la 3.11 (`eq:M-caso`, `eq:sigma-caso`), procedimiento con tres tareas,
  filas de las Tablas 3.8 a 3.10 y párrafo "Diferencia en cómo cambian los contratos".
  Definición de red bipartita en [chapter02.tex](docs/MemoriasTesis/Caballero/chapters/chapter02.tex#L369).
- Parámetros de la corrida fijados en lo que el documento defiende, con tres
  consecuencias. (a) `r_s` pasa de 3–6 % derivado a 18,68 % y 31,63 % medidos del Informe
  Público CORFO 2020, lo que vuelve negativo el subsidio observado, vuelve positivo el
  margen del intermediario en toda la rejilla y obliga a reanclar la ganancia de la MiPyME
  contra el crédito del programa y no contra el mercado. (b) `v_corfo` se elimina del
  modelo en vez de fijarse en cero, de modo que el hueco de la arista mayorista queda
  declarado y no compensado. (c) `tau` queda fijo en 0 y `lambda_A` recorre su rango
  declarado 0,128–0,403. La rejilla pasa de 384 combinaciones con la mitad descartada a 48
  todas admisibles. Cifras nuevas: costo del mandato 44,8 % y 51,4 %, recuperación 65,4 % y
  66,5 %, fricción de equilibrio 0,765 y 0,794. Ver
  [`caballero_caso_chileno.py`](code/caballero/caballero_caso_chileno.py),
  [`caballero_contrafactual_mandato.py`](code/caballero/caballero_contrafactual_mandato.py)
  y la Sección `c3:supuesto-w23` de
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex).

### Agregado
- 2026-12-12. Panel de la Figura 3.3 completado con los Informes Públicos del programa 2018-2024:
  17 de 27 celdas, siete diferencias utilizables en la red Tradicional, y tabla nueva de saldos
  (`tab:panel-saldos`). La conclusión de identificabilidad no cambia (rango 3 de 6). Ver
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex).
- 2026-12-12. `r_s` pasa del Informe Público CORFO 2020 al de 2021 (18,36 % y 28,34 %), para
  que las dos tasas del modelo sean del mismo año que `r_w`. Costo del mandato y recuperación no
  cambian; sí el margen del intermediario (13,63 a 24,11 pp), el subsidio `s` (−4,33 a
  −15,66 pp), el τ de compensación y la especificación con banco (medianas 27,2 % y 20,6 %).
  Ver [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex) y
  [`caballero_caso_chileno.py`](code/caballero/caballero_caso_chileno.py).
- 2026-12-12. Correcciones del autor al capítulo 3 hasta la 3.9.5 (T-35). Introducción, 3.1,
  3.2 y 3.3.3 reescritas, repetición del argumento de la red sacada de la 3.3.2, la 3.4.2 y la
  3.6.3, ELE-7, ELE-5 y DIPRES presentadas en su primer uso, citas textuales con página en
  formato de autor y año, 3.8.4 y 3.9.4 reescritas, menciones a versiones anteriores y a la
  valoración de política retiradas, y celda de 2018 agregada al panel (Cuenta Pública 2018,
  p. 53). El valor central de `lambda_A` pasa de 0,243 a 0,2655, punto medio del rango, y la
  recuperación central pasa de 65,4 % y 66,5 % a 62,3 % y 63,6 %. Ver
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex) y
  [`caballero_caso_chileno.py`](code/caballero/caballero_caso_chileno.py).
- 2026-12-11. Correcciones del autor al capítulo 2 (T-34): registro formal, sin punto y coma
  en la prosa, párrafos de Ψ, autovalores e identificabilidad reescritos, y cifra de brecha de
  financiamiento MiPyME con fuente (IFC 2026). Ver
  [`chapter02.tex`](docs/MemoriasTesis/Caballero/chapters/chapter02.tex).
- 2026-12-10. Simplificación del documento (T-31). Las secciones 2.1 a 2.3 se reescriben
  alrededor de la red que habilita el contrato prohibido; 2.4.3 y 2.4.4 exponen los teoremas
  sin defenderlos; la revisión del código de Venegas, la especificación con banco y la
  distribución de r_m pasan al anexo; el experimento de sensibilidad sale del capítulo 3 al 4.
  Ver [`chapters/`](docs/MemoriasTesis/Caballero/chapters/) y
  [`anexo_a.tex`](docs/MemoriasTesis/Caballero/attachments/anexo_a.tex).
- 2026-12-09. Revisión completa del documento tras la lectura crítica (T-29). Se corrigen los
  pasajes que aún describían la especificación con banco y las cifras que no cuadraban, se
  ajusta el encuadre de «validación» a «aplicación bajo supuestos declarados», se retira la
  auditoría del estimador de Jalan a pedido del autor y se pasa a lenguaje simple (T-28).
  Ver [`Caballero.tex`](docs/MemoriasTesis/Caballero/Caballero.tex) y los capítulos en
  [`chapters/`](docs/MemoriasTesis/Caballero/chapters/).
- 2026-12-09. Sensibilidad de `lambda_A` por tramo de tamaño (T-24). Se declara que el rango
  0,128 a 0,403 es del tramo Micro, que queda como caso base, y se recorren las cotas de la
  ELE-5 para Pequeña, Mediana y Grande. Ver `tab:lambda-tramo` en
  [`chapter04.tex`](docs/MemoriasTesis/Caballero/chapters/chapter04.tex), la cautela del
  denominador en [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex) y el
  bloque 1c de
  [`caballero_corrida_contrafactual.py`](code/caballero/caballero_corrida_contrafactual.py).
- Resultado de invariancia. El costo relativo del mandato y la fracción recuperada no
  dependen del nivel ni de la razón de las tasas dentro de la estructura contable del
  programa, y se mueven menos de un cuarto de punto sobre un rectángulo mucho más ancho que
  el declarado. No es una propiedad general del modelo, ya que con creencias arbitrarias el
  mismo cociente recorre de 0,4 % a 66 %. Fijado por
  `test_el_costo_no_depende_de_las_tasas` en
  [`test_caballero_contrafactual.py`](code/caballero/test_caballero_contrafactual.py) y
  declarado en la Sección `c4:prediccion-contrafactual` de
  [`chapter04.tex`](docs/MemoriasTesis/Caballero/chapters/chapter04.tex).
- Preguntas de investigación reformuladas en
  [`chapter01.tex`](docs/MemoriasTesis/Caballero/chapters/chapter01.tex). Las tres
  originales presuponían que el caso instanciaba el mecanismo bajo la partición anterior,
  que el Capítulo 3 mostró que no lo hacía. Las cuatro nuevas preguntan por las condiciones
  estructurales del mecanismo, por qué predicciones sobreviven a la calibración, por qué
  parte de los primitivos admite estimación y por la sensibilidad a los parámetros no
  observados. Un párrafo deja constancia del cambio y de su razón. El tercer objetivo
  específico se ajusta en el mismo sentido. El Capítulo 5 pasa a responder las cuatro y el
  Capítulo 4 actualiza el mapeo de su sección de alcance.
- Reparto entre los capítulos 3 y 4 según la distinción entre metodología y análisis.
  Al Capítulo 3 pasan el método de los dos ejercicios de referencia, la verificación de la
  implementación con la reproducción de los escenarios publicados, el levantamiento de
  datos del caso chileno y las dos tablas de comparación metodológica. El Capítulo 4 queda
  con los resultados propios primero, después las dos comparaciones de resultados, la
  especificación descartada y el alcance. Afecta a
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex) y
  [`chapter04.tex`](docs/MemoriasTesis/Caballero/chapters/chapter04.tex). Dieciséis
  etiquetas `c4:` pasan a `c3:` y se actualizan sus referencias en los capítulos 2, 3 y 4
  y en el anexo A.
- [`chapter04.tex`](docs/MemoriasTesis/Caballero/chapters/chapter04.tex): se invierte la
  jerarquía de resultados. La corrida de tres agentes pasa a ser el resultado principal,
  con el costo del mandato y la fracción recuperada, mientras que la de cuatro agentes con
  banco de mercado queda en una sección nueva sobre los límites del modelo, junto con el
  argumento de topología y el contraste ELE-7. Se actualiza `tab:comparacion-ocde-corfo` a
  tres agentes y se reescribe la sección de alcance, que organizaba el trabajo restante en
  torno a una entrega de CORFO que no llegó.
- [`chapter01.tex`](docs/MemoriasTesis/Caballero/chapters/chapter01.tex): la introducción
  define la red Alternativa como los mismos tres agentes con la arista directa habilitada,
  en lugar del crédito bancario de mercado.
- [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex): el capítulo
  pasa de la especificación de cuatro agentes con banco de mercado a la de tres
  agentes en que la red Alternativa reconecta el par CORFO--MiPyME. Se reescriben la
  tasa de mercado (deja de ser `M_34` y pasa a ser la opción externa `r_m`), la
  rejilla de supuestos (ocho en vez de nueve, 384 combinaciones en vez de 768), la
  descripción de la matriz de covarianzas por ciclo y el diagnóstico de factibilidad
  (`n = 3` en la cota del Teorema 5).
- [`Caballero.tex`](docs/MemoriasTesis/Caballero/Caballero.tex): resumen reescrito bajo
  el nuevo encuadre, con el costo del mandato como resultado principal. Una plana.
- [`chapter02.tex`](docs/MemoriasTesis/Caballero/chapters/chapter02.tex): reordenada
  la Sección 2.4 para exponer primero el modelo de Jalan completo y después la
  extensión dual de Venegas, en vez de intercalarlos. Ambos se presentan ahora como
  problemas de maximización con sus restricciones, escritos para un lector que los
  ve por primera vez. Se agregan el caso de estudio de la OCDE y una sección que
  declara el carácter ilustrativo de la calibración de la extensión dual.

### Corregido
- La Sección «Ausencia de datos para $W_{23}$» de
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex) cierra la gestión
  de acceso a los registros internos de CORFO, que no obtuvo respuesta dentro del plazo de
  la memoria. El vacío pasa a ser una condición del trabajo y no una espera pendiente.
- `lambda_A` deja de derivarse de la razón de autocensura 111/1.018, que no se
  encuentra ni en el informe oficial de la ELE-7 ni en el microdato. Se ancla en
  el rango de adopción digital de la ELE-5 y se conserva 0,243 como valor central
  ilustrativo. Afecta a
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex),
  [`caballero_caso_chileno.py`](code/caballero/caballero_caso_chileno.py) y
  [`caballero_verificacion_tasas.py`](code/caballero/caballero_verificacion_tasas.py).
- Ubicada la tasa de rechazo del 15 % en el informe oficial de la ELE-7 y añadida
  su URL, junto con la entrada del boletín TIC de la ELE-5, en
  [`referencias.bib`](docs/MemoriasTesis/Caballero/referencias.bib).

### Añadido
- Dos figuras TikZ en
  [`chapter02.tex`](docs/MemoriasTesis/Caballero/chapters/chapter02.tex), que no tenía
  ninguna. `fig:dos-firmas` resuelve el ejemplo mínimo mostrando el tamaño que cada firma
  desea en función del precio, con el desacuerdo de 1/4 contra 3/2 cuando no hay precio y
  el cruce en 5/3 donde ambas quieren 2/3. `fig:particion-dual` contrasta el modelo de una
  red con la extensión dual y hace visible que el portafolio total es fijo, que es el
  supuesto del que depende la identidad del Capítulo 4. `fig:ejemplo5` dibuja la red de
  referencia de tres agentes con su punto estable y la arista prohibida. Las tres son
  TikZ y de elaboración propia, con la fuente del ejemplo citada en cada pie.
- [`chapter05.tex`](docs/MemoriasTesis/Caballero/chapters/chapter05.tex): capítulo de
  conclusiones y recomendaciones, que estaba vacío. Responde una por una las tres
  preguntas de investigación, separa lo que el trabajo establece sobre el modelo de lo
  que establece sobre el caso, y cierra con recomendaciones para quien continúe el
  desarrollo, para cerrar la brecha de datos y para la discusión de política.
- Secciones de comparación de resultados en
  [`chapter04.tex`](docs/MemoriasTesis/Caballero/chapters/chapter04.tex), que no existían.
  Contra Jalan, el contraste es sobre qué puede afirmarse de Sigma, dado que aquel estima
  y este no. Contra Venegas, el contraste es de magnitudes en `tab:comparacion-resultados`,
  a saber 50,8 % de costo de la restricción frente a 49,9 % y 54,6 %, y recuperación
  completa frente a dos tercios. Se excluyen las cifras de reparto de la fuente porque este
  trabajo ya documenta que no se reproducen.
- `umbral_de_signo` y `sigma_maxima_definida_positiva` en
  [`caballero_contrafactual_mandato.py`](code/caballero/caballero_contrafactual_mandato.py),
  que respaldan la tabla `tab:umbral-sigma` del Capítulo 4. Declaran el valor de
  Sigma(CORFO,MiPyME) sobre el cual la recuperación cambia de signo, que va de 0,503 a
  0,883 según la variante y la fricción, y el tope de definición positiva de la variante
  por ciclo, que es 0,848 y no el 0,90 del rango declarado.
- Sección «Cómo se diferencia esta metodología de sus dos referencias» al final de
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex), con la tabla
  `tab:comparacion-metodo`. Contrasta régimen de datos, topología y procedencia de los
  supuestos contra el caso de la OCDE de Jalan y el ejercicio ilustrativo de Venegas, y
  remite al Capítulo 4 para el detalle numérico.
- Antecedente histórico del mandato de segundo piso en la Sección «Contexto
  institucional» de
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex). El mandato
  es una decisión institucional y no una prohibición legal, puesto que el artículo 20
  del DFL 211 de 1960 faculta a CORFO para prestar sin exigir intermediación. CORFO
  operó de primer piso hasta 1990 y cerró esa etapa con una pérdida del orden de tres
  cuartos de la cartera, de modo que el escenario del Capítulo 4 tiene precedente. De
  ahí se separan los dos motivos del mandato, a saber información y riesgo, y se
  registra que la red Alternativa sólo remueve el primero. Fuentes nuevas en
  [`referencias.bib`](docs/MemoriasTesis/Caballero/referencias.bib),
  `foxley_segundo_piso_1998` y `chile_dfl211_1960`.
- [`code/caballero/caballero_identificabilidad.py`](code/caballero/caballero_identificabilidad.py):
  productor versionado de `tab:rango-bipartita`, cuyas cifras estaban calculadas
  fuera del repositorio. Reproduce la tabla publicada y añade el resultado nuevo,
  a saber que la arista CORFO--MiPyME que el mandato prohíbe es la que lleva el
  rango al total para cualquier número de intermediarios.
- Sección «Supuesto para el contrato directo entre CORFO y la MiPyME» en
  [`chapter03.tex`](docs/MemoriasTesis/Caballero/chapters/chapter03.tex). Declara el
  cierre `CIERRE = "mayorista"` de
  [`caballero_contrafactual_mandato.py`](code/caballero/caballero_contrafactual_mandato.py),
  que hasta aquí sólo vivía en el encabezado del módulo, junto con su costo, a
  saber que supone nulo el costo de originación minorista de CORFO.
- [`docs/Diapos/caballero_defensa_tesis/presentacion_modelo_paso_a_paso.tex`](docs/Diapos/caballero_defensa_tesis/presentacion_modelo_paso_a_paso.tex):
  presentación de defensa del modelo ante el profesor guía. Resuelve a mano un
  escenario completo del caso chileno en la vía A y lo compara con la vía B
  sobre el mismo escenario.
- [`code/caballero/caballero_figuras_tikz.py`](code/caballero/caballero_figuras_tikz.py):
  productor versionado de `fig:escenarios-admisibles` y `fig:contrafactual-curvas`,
  cuyas coordenadas estaban escritas a mano dentro del `.tex`. Con
  [`test_caballero_figuras_tikz.py`](code/caballero/test_caballero_figuras_tikz.py)
  la figura ya no puede quedar vieja en silencio al rehacerse una corrida.

### Corregido
- El merge `67a8f7a` del PR #9 (rama `overleaf-2026-09-09-1613`) resolvió
  [`chapters/chapter02.tex`](docs/MemoriasTesis/Caballero/chapters/chapter02.tex)
  tomando una base de septiembre y revirtió la Sección 2.4 a un borrador
  anterior, con la pérdida de las subsecciones Factibilidad y estabilidad,
  Existencia y unicidad del punto estable, Negociaciones bilaterales y
  convergencia, la red de referencia de tres agentes (Ejemplo 5) e
  Identificación y estimación desde datos, y de los 16 `\label` que los
  capítulos 1, 3 y 4 y el Anexo A referencian. Se restaura la Sección 2.4 desde
  `f75df74` conservando las ediciones de Overleaf en las secciones 2.1 a 2.3.
  Tras la restauración no quedan claves de cita sin entrada en `referencias.bib`
  ni referencias cruzadas rotas (`ed9dacd`).

### Cambiado
- `caballero_corrida_caso_chileno.py` persiste una entrada de precio de
  equilibrio por arista, a saber `P_corfo_ifnb`, `P_ifnb_mipyme` y
  `P_mipyme_banco`. El precio es antisimétrico, de modo que una entrada por
  arista basta. El CSV se regeneró con las mismas 812 filas y las mismas
  cifras en todas las columnas previas, de manera que ningún resultado del
  Capítulo 4 se mueve. Habilita `tab:escenario-mediano`, que reporta el
  contrato y el precio del escenario cuya cuota iguala la mediana.
- El `\resumen` de
  [`docs/MemoriasTesis/Caballero/Caballero.tex`](docs/MemoriasTesis/Caballero/Caballero.tex)
  pasa de 200 palabras a tres párrafos de unas 360, porque el límite real de la
  entrega es una página y no un recuento. Con el espacio adicional entran el
  levantamiento de fuentes, la auditoría de la implementación heredada, la capa
  propia y las cifras del Capítulo 4.
- El `\resumen` de
  [`docs/MemoriasTesis/Caballero/Caballero.tex`](docs/MemoriasTesis/Caballero/Caballero.tex)
  se reescribe para un lector que no conoce las fuentes, de modo que presenta la
  motivación, lo desarrollado y los resultados sin vocabulario heredado. En el
  mismo commit se elimina del preámbulo un índice general y cinco líneas `edit`
  que el merge `67a8f7a` de Overleaf dejó entre las definiciones de símbolos, y
  que impedían compilar (`b9cb837`).
- El `\resumen` de
  [`docs/MemoriasTesis/Caballero/Caballero.tex`](docs/MemoriasTesis/Caballero/Caballero.tex)
  pasa a reportar los resultados del Capítulo 4, esto es el mecanismo que no se
  traslada al caso, el reparto predicho frente al observado en la ELE-7 y la
  rama contrafactual, en lugar del diagnóstico de identificabilidad, que queda
  como frase de cierre. Se mantiene el máximo de 200 palabras (`077b19f`).
- `R_M` pasa a la mediana **ponderada por factor de expansión** de los tramos
  Micro y Pequeña 1 de la ELE-7, de (0,1400, 0,1540) a (0,126825, 0,140286),
  adoptando la ponderación como convención única para todo lo que provenga de
  esa encuesta. Se regeneran las dos corridas y se actualizan cuatro valores
  fijados en `test_caballero_contrafactual.py`. `R_W`, `R_S_DECLARADO` y
  `LAMBDA_A_PROPUESTO` no cambian; la mediana MiPyME agrupada es 12,6825 bajo
  las cuatro convenciones probadas, de modo que `r_s` no se mueve.
- `INCONSISTENCIA_R_S` se renombra a `DERIVACION_R_S`: comparar el 3–6 % contra
  el intervalo por tramo era la comparación equivocada. La correcta, contra la
  mediana agrupada, deja 0,32 pp de residuo en ambos extremos.

### Añadido
- `code/caballero/caballero_figura_ele7.py`: productor versionado de
  `fig_ele7_distribucion_tasas.png`. Pondera por `fe_transversal` todas las
  síntesis del panel (b) y los cuartiles del panel (a), de modo que la figura
  deja de contradecir a `tab:ele7-tasas`. Cierra el único hueco de figura del
  Capítulo 3 y se suma al índice de reproducción del README.
- `code/caballero/caballero_verificacion_tasas.py`: recálculo independiente de
  las tasas que declara el Capítulo 3. Confirma las cinco medianas y sus $n$,
  infiere por inversión que la anualización fue compuesta, y determina que el
  intervalo subsidiado 3–6 % se reproduce sólo con un benchmark puntual de
  13,0 %, que el documento no reporta y que no se deriva de la encuesta.
- `README.md`: subsección «Índice de reproducción», con el orden de ejecución, la
  entrada y la salida de cada script y qué cifra del Capítulo 4 sustenta, más la
  declaración explícita de los cuatro resultados que **no** tienen productor
  versionado, a saber `tab:sensibilidad-sigma13`, `tab:reproduccion-escenarios`,
  `tab:reproduccion-dual` y las cinco figuras del documento.
- `code/caballero/`: implementación propia de la memoria, separada de
  `code/audit/` porque aquélla documenta el código de la tesis que se continúa y
  ésta es aporte de esta memoria. Cierra dos huecos sucesivos, a saber que el
  modelo dual tenía su álgebra derivada pero no su implementación numérica, y que
  la Sección 4.5 del Capítulo 4 afirmaba sus cifras sin que hubiera en el
  repositorio código que las produjera. Versionar ese respaldo **no compromete al
  autor con sus cifras**, puesto que siguen abiertas la decisión sobre la
  restricción de balance y el costo de originación minorista de CORFO, y si
  cambian hay que rehacer las corridas; lo que se gana es que lo ya afirmado pase
  a ser auditable. Las cifras que cada archivo produce viven en el capítulo y no
  se repiten aquí. La batería del directorio pasa a 62 pruebas.
  - `caballero_dual.py`: la capa de acoplamiento. Reduce el reparto
    $w_i^T + w_i^A = w_i^*$ a una corrida del mismo Algorithm 1 ya auditado,
    con los primitivos transformados, de modo que no introduce un algoritmo de
    negociación nuevo. Reproduce las utilidades totales publicadas, con 1,4339
    frente a 1,434 en tres agentes y 1,7417 frente a 1,741 en cuatro.
  - `caballero_verificacion_objeciones.py`: re-derivación simbólica de la
    especificación dual, en ocho bloques. Establece que las dos contabilidades
    del riesgo que la tesis de referencia usa son incompatibles entre sí, ya
    que con el riesgo evaluado sobre la exposición combinada el Hessiano
    colapsa y el reparto deja de tener óptimo interior, y que la fórmula de
    $Q^{dual}$ está mal transcrita en el capítulo 3 y en el Apéndice A.1.
    Refuta además una objeción anterior sobre el supuesto de precio único,
    cuya formulación correcta es que ese supuesto no admite punto factible
    bajo restricción.
  - `test_caballero_dual.py`: 25 pruebas en cuatro grupos. El grupo
    `test_discrepancia_*` fija las cifras publicadas que la capa **no**
    reproduce, a saber las tasas de adopción, los volúmenes por red y el
    diferencial de precio, de modo que la brecha quede dentro de la batería y
    no fuera de ella.
  - `venegas_model_corregido.py` y su batería de 21 pruebas: corrige los
    hallazgos H1, H3, H4b y H7 de la auditoría más la validación de $\Sigma$,
    sin modificar `venegas_model.py`, que se preserva como evidencia.
    Verificado que ambos motores entregan valores duales idénticos.
  - `_ruta_audit.py` y `conftest.py`: resuelven en un único lugar la ruta a
    `code/audit`, desde la ubicación del archivo y no desde el directorio de
    trabajo, para que las baterías corran sin `PYTHONPATH`.
  - `caballero_caso_chileno.py` y `caballero_corrida_caso_chileno.py`: el caso
    principal de cuatro agentes, con los primitivos chilenos, el diagnóstico de
    por qué la capa de acoplamiento no corre sobre esa topología y los barridos.
    Producen `caballero_caso_chileno_resultados.csv`, de donde salen las 768
    combinaciones, las 312 admisibles, las medianas de adopción de 20,7 y 16,3
    por ciento y el bloque `resumen_dominancia` con las amplitudes de 6,3 y 23,2
    puntos filtradas y 29,0 sin filtrar.
  - `caballero_contrafactual_mandato.py`, `caballero_corrida_contrafactual.py` y
    `test_caballero_contrafactual.py`: la rama contrafactual del mandato de
    segundo piso, tres agentes, donde la red Alternativa sí reconecta el par que
    la restricción separa. Producen `caballero_contrafactual_resultados.csv`, de
    donde salen el costo del mandato, la fracción recuperada, las dos fricciones
    de equilibrio y la descomposición por coordenada. Las 16 pruebas fijan tanto
    las cifras del informe como la identidad algebraica que hace que la
    recuperación valga 100 por ciento sin fricción, para que el capítulo no la
    cite como hallazgo.
  - `caballero_ele7_canales.py`: reparto de canales de financiamiento de las
    MiPyMEs en la ELE-7, ponderado por el factor de expansión. Reproduce la tabla
    por tramo y las tres cifras derivadas que el capítulo comenta, con la
    coexistencia en 93,00 por ciento, la participación bancaria entre empresas
    con deuda formal en 99,49 y la declaración de no usar fuente alguna en 7,34.
    El extracto de microdatos que toma como entrada no se versiona por su tamaño.
  - `entorno.txt`: declaración de versiones del directorio, equivalente a la de
    `code/audit/entorno.txt`, de la que **difiere** porque la auditoría se corrió
    en un entorno posterior. Deja constancia además de que ninguna figura del
    documento se construye dentro de `code/`.
- `.gitignore`: el repositorio no tenía uno. Cubre artefactos de Python, de
  LaTeX y de Quarto; las excepciones deliberadas están anotadas en el propio
  archivo.
- `README.md`: bloque de estructura actualizado, subsección con los comandos de
  las tres baterías y nota de estado de la capa dual. Se corrigió la
  afirmación de que el 100 % de recuperación de bienestar requería una
  implementación numérica inexistente.
- `code/audit/`: auditoría completa del código de la tesis de Venegas, previa a
  la calibración con datos reales (branch `audit/venegas-code`). Ningún archivo
  del autor original fue modificado; se tratan como evidencia.
  - `AUDITORIA_VENEGAS.md`: informe por severidad, con veredicto de
    reproducibilidad e implicancias para la calibración con datos externos.
  - `venegas_model.py`: núcleo numérico extraído del `.qmd` como transcripción
    fiel, con los defectos preservados y anotados; equivalente bit a bit al
    original en ambos escenarios del Ejemplo 5.
  - `metricas_tesis.py`: capa de métricas del capítulo 4 (volumen bilateral,
    posiciones, utilidad media-varianza) recuperada por ingeniería inversa —
    ningún archivo versionado la calculaba — más los parámetros del escenario
    de 4 firmas declarados en la tesis.
  - `verificacion_algebraica.md`: cuatro derivaciones verificadas con SymPy
    contra el modelo declarado en la tesis, resolución del `# todo` de la
    solución de Sylvester y extensión al modelo dual.
  - `test_venegas_model.py`: 30 pruebas (regresión de resultados publicados,
    captura de defectos, álgebra y cobertura).
  - `Verificacion_Derivaciones_rescatado.py`: verificación simbólica del modelo
    dual, rescatada de `code/.ipynb_checkpoints/` donde estaba mal versionada.
  - Inventario de cobertura, réplicas de las tablas del capítulo 4, barridos de
    convergencia y tres figuras del informe.

- `docs/MemoriasTesis/Caballero/Diapositivas.tex` queda completo y compilable:
  se agregan sus cuatro dependencias que faltaban desde el sync original de
  Overleaf (commit `801e1a4`) — `Flecha-Uandes-Blanco.png`, `Flecha-Uandes.png`,
  `logoFICA.png` y `references.bib` (bibliografía propia de la presentación,
  independiente de `referencias.bib` de la memoria).
- `docs/MemoriasTesis/Caballero/font/DMSans.ttf`: fuente variable oficial de
  Google Fonts (licencia OFL, incluida en `font/OFL.txt`) que reemplaza a los
  tres archivos estáticos por peso (`DMSans-Medium/SemiBold/Bold.ttf`) que el
  `.tex` original esperaba y que Google ya no distribuye por separado.

### Corregido
- `README.md`: la descripción de `code/Financial_Networks_Stability.qmd` le
  atribuía el modelo dual, los cálculos de bienestar y los scripts de los
  escenarios 3F/4F. La auditoría establece que el archivo contiene solo el
  núcleo numérico y la réplica del Ejemplo 5. Se agrega una nota de estado con
  qué resultados de la tesis son reproducibles hoy y cuáles no.
- `docs/MemoriasTesis/Caballero/Diapositivas.tex`: se reescribe el bloque de
  configuración de tipografía (`\setsansfont`, `\newfontfamily`) para
  seleccionar los pesos Medium/SemiBold/Bold como instancias nombradas
  (`wght=500/600/700`, `opsz=14`) de la fuente variable única `font/DMSans.ttf`,
  en vez de archivos sueltos por peso que ya no existen.
- `docs/MemoriasTesis/Caballero/chapters/chapter02.tex` (Marco Teórico):
  revisión ortográfica y gramatical completa tras la edición en Overleaf
  (acentuación, concordancia y fragmentos de oración sin verbo). Se
  resuelven además tres comentarios pendientes de Overleaf:
  - Se atribuye la definición general de redes (nodos/vínculos, decisión
    estratégica costo-beneficio) a `jackson_strategic_1996` (Jackson &
    Wolinsky, 1996), la referencia fundacional del concepto de estabilidad
    por pares (\textit{pairwise stability}) usado más adelante en el
    capítulo.
  - Se precisa la cifra de "comisiones sustanciales" por transferencias
    internacionales con datos del *World Bank Remittance Prices Worldwide*
    (`world_bank_rpw_2025`): costo promedio mundial 6,36\%, 4,59\% por
    canales digitales vs. 7,30\% por canales no digitales.
  - Se agrega el dato de exclusión financiera (~2 mil millones de adultos,
    38\% de la población adulta mundial en 2014) a la cita ya existente
    `singer_financial_2017`.
- `docs/MemoriasTesis/Caballero/referencias.bib`: se agregan las entradas
  `jackson_strategic_1996` y `world_bank_rpw_2025` (34 entradas en total).

### Añadido
- `docs/MemoriasTesis/Caballero/ESTRATEGIA_Semestre2.md`: plan de trabajo y
  calendario de hitos para el segundo semestre (agosto–diciembre 2026).
- README.md del repositorio enriquecido con la línea de trabajo Venegas → Caballero
  y el objetivo de publicación.
- `docs/MemoriasTesis/Caballero/chapters/chapter01.tex` (Introducción):
  contexto de mercado (shadow banking / NBFI, FSB 2024), objetivo general y
  las tres preguntas de investigación heredadas de `Hito_2.tex`, reformuladas
  en su versión homogénea (sin extensión a agentes heterogéneos) y con foco
  en la validación empírica de PT2.
- `docs/MemoriasTesis/Caballero/chapters/chapter02.tex` (Marco Teórico):
  consolidación de la revisión de modelos de redes financieras
  (Eisenberg-Noe 2001, Elliott et al. 2014, Jalan & Chakrabarti 2024) y del
  modelo dual de Venegas (2024), incluyendo el resultado de recuperación de
  bienestar y las oportunidades de mejora identificadas en `Hito_1.tex`.
  Ampliado posteriormente (de 131 a 340 líneas) con mayor profundidad
  teórica siguiendo el nivel de detalle del capítulo homólogo de Venegas:
  propagación de riesgo y estabilidad de redes (Glasserman & Young 2016,
  Acemoglu et al. 2015); mercados de dos lados y competencia entre
  plataformas (Economides 1996, Rochet & Tirole 2003, Armstrong 2006,
  Caillaud & Jullien 2003); arbitraje regulatorio (Kane 1977, Buchak et al.
  2018, Gorton & Metrick 2010); adopción tecnológica y dependencia de
  trayectoria (Katz & Shapiro 1985, Farrell & Saloner 1986, Arthur 1989); y
  una nueva sección de blockchain/DeFi (Nakamoto 2008, Cong & He 2019,
  Makarov & Schoar 2021, Huberman et al. 2021, Schär 2021, Werbach 2018,
  Zetzsche et al. 2020, Auer et al. 2023) conectada explícitamente con los
  parámetros $\tau$ y $\lambda_A$ del modelo dual.
- `docs/MemoriasTesis/Caballero/chapters/chapter03.tex` (Desarrollo
  Metodológico): cruce de `ESTRATEGIA_Semestre2.md` con
  `Propuesta_de_Hitos_PT2.tex`, documentando el nuevo orden de hitos
  acordado con el profesor guía (Hito I = prueba de factibilidad empírica el
  27/09; Hito II = calibración y aplicación el 08/11) — pendiente de
  confirmación por escrito, ver PR #2.
- `docs/MemoriasTesis/Caballero/referencias.bib`: 6 entradas iniciales
  (Jalan & Chakrabarti ×2, Eisenberg y Noe, Elliott et al., Venegas, FSB
  2024) más 25 entradas adicionales para el enriquecimiento del marco
  teórico, todas reutilizadas desde
  `docs/MemoriasTesis/Venegas/referencias.bib` (32 entradas en total, incluyendo
  `cornell_valuing_2020`, ya presente antes de este PR).
- `docs/MemoriasTesis/Caballero/mapeo_literatura.md`: tabla de mapeo
  tema → cita → fuente usada para el enriquecimiento del capítulo 2.

## 2026-08-18 — `9831636` fin PT1 pre planificación PT2

### Añadido
- `docs/MemoriasTesis/Caballero/Hito_1.tex`: revisión crítica de la tesis de
  Venegas (2024) — marco teórico, modelo dual, resultados de los cuatro
  escenarios (3F/4F, con/sin restricción) y tres oportunidades de mejora
  (calibración empírica, dinámica de adopción, riesgo sistémico/contagio).
- `docs/MemoriasTesis/Caballero/Hito_2.tex`: propuesta metodológica — extensión
  del modelo dual de Venegas a agentes heterogéneos en aversión al riesgo
  (γ_i) y creencias sobre retornos (μ_i), con tres preguntas de investigación
  derivadas.
- Cierra el primer semestre de la memoria de Eduardo Caballero
  (co-autoría: educaballero007).

## 2026-04-30 — `a69d9a0` inicio trabajo Caballero

### Añadido
- Se habilita `docs/MemoriasTesis/Caballero/` como carpeta de trabajo de la
  nueva memoria de pregrado (plantilla de Ingeniería UAndes clonada desde la
  estructura de Venegas).

### Reorganizado
- Diapositivas y material de `Data Storage` reubicados bajo `docs/Diapos/`.

## 2026-04-02 — `02cbf8c` pre memoria Caballero

### Añadido
- Notebooks `Verificacion_Derivaciones.{ipynb,py}` con la verificación numérica
  de las derivaciones del modelo dual, y figuras adicionales de sensibilidad
  (`docs/Diapos/`) usadas como material previo a la incorporación de Caballero.

## 2025-06-03 — `809fac3` benchmarks jalan

### Añadido
- Benchmarks numéricos contra el modelo base de Jalan & Chakrabarti (2024)
  que sustentan los resultados reportados en la tesis de Venegas.

## 2024-08 a 2024-11 — Tesis de magíster de Hernán Venegas

### Añadido
- `docs/MemoriasTesis/Venegas/memoria.tex` y capítulos: desarrollo completo de
  *Financial Networks & Technological Innovation: A Dual-Network Model*,
  extensión del modelo de Jalan & Chakrabarti (2024,
  [10.1287/opre.2022.0678](https://doi.org/10.1287/opre.2022.0678)) a redes
  duales (Tradicional/Alternativa).
- `code/Financial_Networks_Stability.qmd`: notebook Quarto/Python con los
  escenarios numéricos (Ejemplo 1, Ejemplo 5, redes 3F/4F con y sin
  restricción, caso dual-network) — commits `7fd5ae9` (parametrización y
  extensión del modelo de Jalan et al.), `e25e398`–`e2f9e39` (iteración de
  ejemplos), `ce9dd82`/`fad0b55` (Ejemplo 5 con y sin restricciones).
- Definición de título de la tesis (`7072c18`, 2024-08-21).
- Presentación de defensa en `docs/Diapos/slides_defensa.tex`.

## 2022-09-02 — `8524420` Initial Overleaf Import

### Añadido
- Importación inicial del repositorio desde Overleaf: plantilla de memoria de
  Ingeniería UAndes y estructura base de carpetas (`docs/`, `code/`).
