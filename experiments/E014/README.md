# Planlock E0.14 · Selección de una configuración de entrenamiento

Este experimento mide una carga sintética fija de 28.342.016 parámetros en FP32. Usa PyTorch, FSDP2, paralelismo tensorial y AdamW con dos procesos. Cada proceso recibe dos secuencias de 64 tokens por paso. El cálculo de los expertos es local. Los resultados describen esta carga y este equipo. El estudio ciego de huellas de comunicación sigue abierto.

## Uso en Kaggle

Importa **Planlock-E014-Kaggle.ipynb**, elige dos T4 y pulsa **Run All**. El ZIP de **Output** contiene los scripts ejecutados, las mediciones de ambos procesos, la decisión en JSON y el registro de diagnóstico. El cuaderno es autónomo. Para regenerarlo desde el repositorio, ejecuta `python make_notebook.py` en la carpeta E014.

Deja los tres límites en `None` para la primera exploración. Después puedes cambiar los valores y ejecutar las celdas de nuevo en el mismo kernel. Si cambia el software o el equipo, fuerza una nueva medición con `RECALIBRAR = True`. Cada decisión lleva un nombre propio. Si la primera comprobación funcional falló, revisa el registro y vuelve a medir antes de utilizar los resultados.

La calibración ejecuta opciones que pueden superar los límites solicitados. Los límites son criterios de selección posteriores a la medida, no un mecanismo para restringir el consumo físico. Un fallo de los trabajadores interrumpe la calibración y queda en `failure.json`. Una medición parcial o con errores de equivalencia no se reutiliza.

## Qué se compara

| Clave | Bloques retenidos | Bloques recalculados |
|---|---|---|
| base | Ninguno | Ninguno |
| early | 1 a 5 | Ninguno |
| late | 5 a 9 | Ninguno |
| replay | Ninguno | 0 a 6 |
| compact | 5 a 9 | 0 a 6 |
| light | 8 y 9 | Ninguno |
| tail_r6 | 5 a 9 | 0 a 5 |
| k1_r0 | 9 | Ninguno |
| k3_r1 | 7 a 9 | 0 |
| k4_r3 | 6 a 9 | 0 a 2 |

Las seis primeras son reglas reproducibles a mano. Se incluye la compacta como referencia manual porque E0.13 comprobó la equivalencia de su configuración. En el análisis histórico, la repetición `torch_match` sirve de control adicional para la compacta. El presupuesto de retención es como máximo la mitad de los bytes de los bloques repartidos. Las diez opciones se prueban en orden aleatorio reproducible y después en orden inverso.

Cada opción usa dos procesos nuevos y el mismo estado inicial. Las entradas cambian entre rondas. Se comprueban salidas y pérdidas en cada paso, pesos, gradientes y momentos de AdamW en tres puntos, la secuencia de TP y el inventario de colectivas FSDP en un paso instrumentado. Cada ronda GPU tiene cinco pasos de calentamiento, una captura y seis pasos cronometrados. El tiempo de un paso es el máximo de ambos procesos.

## Cómo se toma la decisión

Se descarta cualquier opción que exceda el control en una GPU o ronda en el pico asignado durante el arranque, el pico asignado en los pasos medidos o el incremento sobre el inicio del paso. Los límites adicionales siempre restringen esta selección.

- `--allocated-mib` limita el mayor pico asignado de arranque y entrenamiento. Un MiB equivale a 1.048.576 bytes.
- `--reserved-mib` limita, por separado, la mayor reserva de PyTorch en arranque y entrenamiento. Otros usos de VRAM quedan fuera.
- `--slowdown-pct` limita el aumento de la mediana de tiempo frente al control.
- `speed` ordena por mediana de tiempo. `memory` ordena por pico total asignado y desempata por reserva y tiempo. `communication` ordena por bytes de entrada evitados en FSDP y desempata por tiempo. Los bytes se contabilizan por proceso y no miden tráfico físico.
- `best_observed` muestra la mejor opción viable. `best_manual` usa las mismas restricciones. `default` conserva la base cuando cabe. Si no queda ninguna opción, el resultado es `no_fit` y la política predeterminada queda vacía.

La calibración y las comprobaciones en CPU son exploratorias. Se distinguen las mejoras de una regla manual frente a la base y las mejoras atribuibles a una alternativa nueva frente a la mejor regla manual. La reducción de llamadas, por sí sola, no demuestra una aceleración. Una diferencia de capacidad exige probar la carga útil antes inviable.

## Ejecución y auditoría

Ejecuta estos comandos desde E014. La salida se escribe fuera del código. En el repositorio, sustituye `../run` y el resto de destinos por rutas en la carpeta externa de datos. Para auditar registros existentes basta Python 3.10 o posterior. Para medir hace falta el entorno de PyTorch compatible con E0.12.

```sh
python -m unittest test_tune test_matrix
python calibrate.py ../run
python tune.py ../run --out ../decision.json
python tune.py ../run --allocated-mib 270 --reserved-mib 406
python tune.py ../run --goal communication --slowdown-pct 5
```

Para una comprobación local sin GPU usa `python calibrate.py ../cpu --cpu --rounds 1`. Gloo y MemTracker miden almacenamiento de tensores en CPU. De los cinco pasos posteriores a la captura, dos se usan para medir almacenamiento y tres para tiempos. La prueba CPU no permite estimar la VRAM. Una segunda ejecución del mismo comando verifica el entorno y los registros guardados antes de reutilizarlos. El identificador incluye el equipo, PyTorch, los ajustes de ejecución, el inventario del modelo y el código de medición. La ocupación instantánea puede cambiar y conviene volver a medir si cambia la carga del equipo. Las sumas de comprobación detectan cambios accidentales y no acreditan el origen de los datos.

`tune.py` también acepta una carpeta de mediciones E0.13 para repetir decisiones sin ejecutar el código archivado. Esos datos no son una calibración reutilizable de E0.14.

## Comprobar la elección

La verificación funcional ejecuta una alternativa y la base con otros lotes. Se puede solicitar con `--smoke` al congelar la elección. La prueba usa un único bloque, queda fuera de las cinco sesiones y no autoriza cambiar el valor predeterminado.

Para abrir una comparación formal, la calibración GPU debe observar al menos un 5 % de mejora en el objetivo de tiempo o de memoria. El cuaderno genera una propuesta cuando se cumple esa condición. Para reproducir la comparación de velocidad desde E014 se pueden usar los siguientes comandos.

```sh
python confirm.py freeze ../run ../speed.json --goal speed
python confirm.py session ../run ../speed.json 1 ../s1
python confirm.py combine ../run ../speed.json ../result.json ../s1 ../s2 ../s3 ../s4 ../s5
```

Repite el segundo comando en cinco sesiones independientes, cambiando el número y la carpeta de 1 a 5. Conserva la calibración y el archivo de decisión congelado. Cada sesión prueba dos bloques de diez pares con orden inverso y lotes nuevos. Si la referencia manual difiere del control, también se ejecuta la base para verificar los límites. El agregador vuelve a auditar los registros, el orden y las entradas de cada sesión. La independencia de los entornos debe verificarse por separado.

Para velocidad se calcula la mediana del ahorro porcentual de los 20 pares de cada sesión. Para memoria se compara el máximo asignado de cada sesión. Se informa de las cinco mejoras, su mediana y su rango observado. El criterio exige una mediana de al menos el 5 %, dirección favorable en cuatro de cinco sesiones y ningún incumplimiento del presupuesto. No se agrupan 100 pasos como muestras independientes ni se aplica una política de forma automática.
