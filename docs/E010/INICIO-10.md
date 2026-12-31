# Planlock E0.10 | Entrada y salida distribuidas

Consultar vocab-report.json. Se mantienen los datos sintéticos, la topología de ocho procesos CPU y los controles descritos en INICIO-09.md. vocab4 incluye captura y vocab5 la desactiva. Los tres pasos de ambos coinciden en los resúmenes y huellas. El error máximo del gradiente frente al modelo completo en el primer paso es 7,45 × 10^-8 (esta magnitud también corrige el exponente de INICIO-09.md para tp3, véase tp-trace-report.json).

## Comparación con TorchTitan

Se verificó la configuración de decoder_sharding.py de la revisión fijada. Ambas matrices de vocabulario se dividen por filas, como en la configuración de referencia. Se usa el forward de nn.Embedding con DTensor para que el vocabulario se enmascare una sola vez. Si el control TP devuelve un gradiente replicado se redistribuye por filas antes de comparar. FSDP2 conserva 512 × 256 elementos de cada matriz por proceso de su etapa.

La topología lógica usa PP 2, TP 2, EP 2 sobre las mismas parejas, DP shard 2 y CP 1. El montaje reparte secuencias completas por lote, reúne los índices antes de la tabla y devuelve las puntuaciones por lote para evaluar la pérdida. El plan nativo con paralelismo de secuencia replica los índices y mantiene la salida fragmentada por vocabulario. Gloo sustituye la redistribución de salida por all-gather y partición local. Queda abierta la validación del entrenador nativo, de la pérdida distribuida y de E6.

## Alcance de las cifras

De 7.304 registros de participantes en el calendario, 1.248 se contrastan con patrones adaptados de cinco plantillas y 96 con las dos conversiones de esta prueba. Se comprueban orden, módulo, grupo, operación, forma y bytes en esos 1.344 casos. Los demás se revisan por recuentos de operadores y etiquetas según la ejecución observada. Hay 2.888 registros c10d sin grupo resuelto. La captura excluye la sincronización manual posterior al calendario. Las cifras no son tráfico físico, tiempos ni memoria máxima. No hubo validación ciega. Las 121 puntuaciones fuera de tolerancia corresponden únicamente al primer paso frente al modelo sin TP.

## Reproducción desde Planlock

Usar las dependencias de la fase 09. Para auditar las evidencias basta Python.

    python scripts/e0_vocab_audit.py ..
    python -m unittest discover -s tests

Para repetir en carpetas nuevas copiar candidate03.json a nuevo y ejecutar en PowerShell con el entorno de la fase 09.

    $env:PL_TRACE='1'
    python scripts/e0_vocab.py ../../titan ../../nuevo/vocab4
    $env:PL_TRACE='0'
    python scripts/e0_vocab.py ../../titan ../../nuevo/vocab5
    python scripts/e0_vocab_audit.py ../../nuevo

## Comprobación aislada

El cuaderno Planlock-E010-Kaggle.ipynb contiene el script completo. Requiere dos GPU y NCCL. Compara una tabla y una proyección con el control completo incluyendo los índices 1023 y 1024. Solo se ejecutó localmente la variante CPU con python scripts/e0_vocab_probe.py --cpu. Ver probe-cpu.json. No se modificó GitHub.
