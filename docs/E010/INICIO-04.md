# Planlock E0 · Comunicaciones distribuidas en CPU

El resumen actual es distributed.json. Las carpetas bridge1, dense1 y pp1 contienen 18 registros por proceso de tres ejecuciones independientes en Windows con Gloo y PyTorch 2.16 CPU. Se utilizó TorchTitan 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6. No se consultaron cambios de código de la población reservada.

## Cómo verificar

Desde la carpeta Planlock con Python 3.12. La primera orden solo necesita la biblioteca estándar.

```sh
python scripts/e0_distributed_audit.py ..
python scripts/e0_native_audit.py ..
python -m unittest discover -s tests
```

Para regenerar los registros en otra carpeta, usar el entorno de TorchTitan y PyTorch con Gloo. Ejecutar por separado. Los destinos deben ser nuevos. El auditor requiere los tres directorios bajo una misma raíz.

```sh
python scripts/e0_bridge.py ../../titan ../../nuevo/bridge1
python scripts/e0_dense_slice.py ../../titan ../../nuevo/dense1
python scripts/e0_dense_pp.py ../../titan ../../nuevo/pp1
python scripts/e0_distributed_audit.py ../../nuevo
```

## Qué se ha demostrado

**Expertos y dos etapas.** Ocho procesos construyeron la malla de PE_moe con ParallelDims adaptado a CPU. Se verificaron los miembros de los grupos pp, tp, ep, fsdp y efsdp con reducciones. Los grupos tp y ep contienen los mismos pares de participantes en esta configuración, pero cumplen funciones distintas. El distribuidor AllToAllTokenDispatcher de TorchTitan intercambió asignaciones de 16 tokens por proceso, tres expertos por token y ancho 256. Se usaron expertos sintéticos que multiplican por un escalar distinto y dos etapas conectadas mediante envíos explícitos. Esto permite calcular la salida y el gradiente de entrada por otra vía. El error fue cero en las tres pruebas.

| Enrutamiento | Asignaciones en las dos etapas | Mínimo por proceso | Máximo por proceso |
|---|---:|---:|---:|
| Equilibrado | 384 | 48 | 48 |
| Desigual | 384 | 4 | 92 |
| Destino vacío | 384 | 0 | 96 |

Las asignaciones cuentan cada etapa. No equivalen a tokens únicos. El auditor recalcula el histograma de cada experto y comprueba la correspondencia entre envíos y recepciones.

**Llama y distribución de parámetros.** Ocho procesos reprodujeron los ejes de réplica, partición y contexto de tamaño dos cada uno. El grupo FSDP combinó partición y contexto en grupos de cuatro. Se agruparon 13 normalizaciones reales de Llama en una sola unidad, aplicada en paralelo a entradas sintéticas. Se observaron dos AllGather, un ReduceScatter y un AllReduce por proceso. El error absoluto máximo de gradiente fue 2,3842 × 10⁻⁷. La reunión de contexto se comprobó aparte con datos conocidos. Falta validar la atención distribuida completa.

**Llama y etapas.** Dos procesos recorrieron las cuatro etapas virtuales del manifiesto con las seis capas de depuración, atención SDPA y un microlote en FP32. Cada proceso conservó una copia del modelo para la referencia y ejecutó solo sus etapas en la prueba distribuida. Se enviaron activaciones por las tres fronteras y gradientes en sentido contrario. La salida y los gradientes de 45 tensores coincidieron exactamente. El orden de ejecución fue manual.

## Decisión

Mantener E0 abierto. La evidencia de componentes respalda la mecánica de las comunicaciones. Quedan pendientes el planificador nativo intercalado, la combinación simultánea de los ejes de las configuraciones completas, las rutas de entrenamiento de los expertos reales y la conciliación de las huellas completas. Los controles E6 del informe 03 siguen siendo provisionales. La siguiente prueba local recomendada es repetir la partición de Llama con el planificador de PyTorch y varios microlotes, conservando la referencia numérica. El paquete mantiene los resultados anteriores para su comparación.
