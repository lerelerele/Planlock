# A1 · Repetición del ensayo de vocabulario de E0.10 en Windows

**31 de diciembre de 2026.** Identificamos los grupos de los 7.304 registros de participantes que contiene la traza sintética. Se resolvieron los 2.888 que carecían de etiqueta. E0 permanece abierto. La prueba cubre la parte de A1 que se puede repetir con Gloo en este equipo.

## Entorno y controles

Se usaron Python 3.12.13, PyTorch 2.16.0+cpu, Gloo, ocho procesos con un hilo de cálculo cada uno y TorchTitan en `9a711521ac2973fe230a3f38efc6aedfc7d1f9c6`. El trazador de Planlock corresponde a `278bb63`. Se conservan las mallas, las semillas, los lotes sintéticos, la precisión y las tolerancias de E0.10. La tolerancia absoluta es 2e-6 y la relativa es 2e-5. El auditor mantiene sus límites absolutos adicionales.

Cada ejecución completa tres pasos de optimización AdamW. En la primera ronda se activó la captura en vocab4 y después se ejecutó el control sin captura en vocab5. En la segunda se invirtió el orden. Se iniciaron ocho procesos nuevos en cada ejecución. Los 16 archivos de rangos y los dos informes JSON coincidieron byte por byte entre rondas al comparar modos equivalentes.

| Grupo | Paso 1 | Paso 2 | Paso 3 | Total | Antes sin identificar |
|---|---:|---:|---:|---:|---:|
| FSDP | 792 | 792 | 792 | 2.376 | 2.376 |
| TP | 1.168 | 1.168 | 1.168 | 3.504 | 288 |
| EP | 400 | 400 | 400 | 1.200 | 0 |
| PP | 96 | 64 | 64 | 224 | 224 |
| Total | 2.456 | 2.424 | 2.424 | 7.304 | 2.888 |

Cada fila suma observaciones locales de los participantes. Los datos se refieren a una ronda. Cada llamada entre dos procesos origina dos observaciones. El auditor cotejó 3.652 parejas en 16 grupos utilizados. TP y EP comparten miembros, pero se distinguen por el identificador de grupo. De las 304 llamadas c10d AllReduce pendientes, 288 pertenecen a TP y 16 a PP durante la inicialización. FSDP explica 1.980 AllGather y 396 ReduceScatter. PP explica también 104 envíos y 104 recepciones.

## Qué comprueba cada auditor

- `e0_vocab_audit.py` sigue admitiendo el formato original sin deducir etiquetas ausentes. Para la captura nueva exige el registro de los grupos de ambos trabajos y contrasta los nombres y miembros de cada llamada con los dos participantes. Comprueba el orden y volumen en TP y FSDP, los dos sentidos en PP y la conservación del total de tokens en EP, permitiendo repartos desiguales.
- `e0_vocab_replay.py` verifica la referencia histórica, los 7.304 eventos en orden, las etiquetas conocidas y los datos de entrenamiento de ambas ejecuciones. La referencia incluye únicamente los 16 registros de rangos originales, el mapa candidato y el informe de vocabulario. Su huella se calcula sobre los JSON canónicos. Solo se admiten como novedades los registros de grupos, los campos de identificación y la resolución de etiquetas pendientes.
- Las 4.980 huellas por ejecución corresponden a cinco campos de los 332 registros de parámetros repartidos entre los ocho rangos en cada uno de los tres pasos. Las huellas coinciden con E0.10 tanto en vocab4 como en vocab5. Las diferencias máximas observadas entre el control con TP y el calendario fragmentado en salidas, sincronización y actualización de AdamW fueron cero. El máximo del gradiente frente al modelo completo en el primer paso fue 7,45 × 10⁻⁸.
- Se conserva el dato de E0.10 de 121 puntuaciones individuales fuera de tolerancia frente al modelo **sin** TP en el primer paso, sin cambios de la clase con mayor puntuación. PyTorch avisó de que desactivaba autocast para FP32 en CPU y del posible efecto de operaciones in situ en vistas FSDP. No se modificaron las comprobaciones para omitir esos avisos.

## Límites

El trazador de despacho no observa todas las llamadas de DTensor ni todas las de retropropagación. Se mantienen los 1.344 eventos del avance contrastados con patrones de la prueba, de los que 1.248 corresponden a cinco plantillas adaptadas y 96 a conversiones del montaje. Los demás controles de grupo y de parejas no validan por sí mismos los siete campos de cada plantilla. Falta conciliar la ejecución nativa de PE_moe y PE_dense con NCCL. No se han calculado E6, firmado el protocolo ni abierto la muestra ciega.

## Reproducción sin PyTorch

Desde el repositorio, indica la carpeta donde se descomprimió el paquete de esta repetición. Verificar no escribe resultados. El argumento de referencia también puede ser el ZIP completo original de E0.10.

~~~powershell
$D = (Resolve-Path '..\Planlock-datos\A1-Windows').Path
python scripts/e0_vocab_audit.py "$D/reference"
python scripts/e0_vocab_replay.py "$D/first" "$D/reference"
python scripts/e0_vocab_replay.py "$D/reverse" "$D/reference"
~~~

## Repetir el cálculo

Se necesita el entorno de CPU de la fase 09 y un checkout limpio de TorchTitan en la revisión fijada. Las rutas de salida deben estar fuera del repositorio. Usa las órdenes siguientes en una sesión de PowerShell con ese entorno activo. Se preserva el paquete original.

~~~powershell
$T = (Resolve-Path '..\titan').Path
$R = Join-Path $env:TEMP ('pl-a1-' + [guid]::NewGuid().ToString('N'))
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$ErrorActionPreference = 'Stop'
foreach ($name in @('first', 'reverse')) {
    $out = New-Item -ItemType Directory -Path "$R/$name" -Force
    Copy-Item -LiteralPath "$D/reference/candidate03.json" -Destination $out.FullName
    $order = if ($name -eq 'first') { 4,5 } else { 5,4 }
    foreach ($n in $order) {
        $env:PL_TRACE = if ($n -eq 4) { '1' } else { '0' }
        python scripts/e0_vocab.py $T "$R/$name/vocab$n"
        if ($LASTEXITCODE -ne 0) { throw "Falló $name vocab$n" }
    }
    python scripts/e0_vocab_replay.py "$R/$name" "$D/reference" --save
    if ($LASTEXITCODE -ne 0) { throw "Falló la verificación de $name" }
}
~~~

La opción `--save` crea los dos informes en un directorio de resultados nuevo. Si ya hay informes, verifica sin esa opción. El registro de grupos solo se valida en el formato nuevo.
