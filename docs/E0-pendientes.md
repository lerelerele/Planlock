# E0 · Inventario de las comprobaciones pendientes

El análisis se limita al paquete sintético E0.10. La muestra ciega permanece cerrada. La medición de memoria E0.13 y la referencia de inferencia E0.17 no intervienen en el estudio de estabilidad.

## Identificar el grupo real

De los 7.304 eventos locales de participantes de `vocab4`, 3.216 están etiquetados como TP, 1.200 como EP y 2.888 carecen de grupo identificado. En el avance se contrastaron en detalle 1.344 eventos. No se ha validado el paso completo.

| Operación sin grupo identificado | Registros |
|---|---:|
| AllGather | 1.980 |
| ReduceScatter | 396 |
| AllReduce | 304 |
| Envío | 104 |
| Recepción | 104 |

**Actualización del 31 de diciembre de 2026.** `scripts/e0_vocab.py` registra ahora todos los grupos de proceso que crea cada rango, con su nombre c10d, la malla unidimensional a la que pertenecen y sus miembros globales, y resuelve el grupo en las dos familias de llamadas. Antes solo se leía en las llamadas funcionales. Cada evento guarda además `group_name` y `members`. En una ejecución de comprobación en Linux con PyTorch 2.16.0 y Gloo, los 2.456 eventos del primer paso quedaron identificados en los ocho rangos, con 792 de FSDP, 1.168 de TP, 400 de EP y 96 de PP. Los AllGather y ReduceScatter antes pendientes pertenecen al grupo FSDP. En ese equipo el control numérico entre el calendario fragmentado y el de serie superó la tolerancia absoluta de 2e-6 en el segundo paso (hasta 3,9e-6), de modo que los pasos 2 y 3 no se completaron. La tolerancia no se ha modificado. Falta repetir los tres pasos en el equipo Windows original y regenerar `vocab4`, `vocab5` y `vocab-report.json`. Sigue sin validarse la ejecución nativa.

Para la ejecución nativa, `scripts/e0_native_trace.py` lanza el entrenador sin modificar de la revisión fijada y guarda por rango los grupos y todas las colectivas. Intercepta las llamadas en los métodos del grupo de proceso y en los operadores funcionales, sin modo de despacho. Un ensayo en CPU con Gloo de `PE_moe` completó un paso con 6.156 llamadas, ninguna sin grupo. El ensayo sustituye el núcleo de atención y no es evidencia. El modo de despacho usado en E0.10 no ve las colectivas que DTensor emite desde su propio gestor ni las de la retropropagación de las colectivas funcionales, de modo que los 7.304 registros son una cota inferior. La traza con NCCL de `PE_moe` en 8 GPU ya está conciliada (sección siguiente). Falta la de `PE_dense` en 32 GPU. Las órdenes están en `REPRODUCIBILITY.md`.

La primera tarea era registrar el grupo y sus miembros al crear los grupos de proceso y cruzarlos con la llamada observada. Los AllGather y ReduceScatter suman 2.376 registros, el 82,27 % de los pendientes. El tipo y la forma del tensor por sí solos no identifican una malla.

## Traza nativa de `PE_moe`

El 31 de diciembre de 2026 se ejecutó un paso en ocho GPU con NCCL 2.32.3 y PyTorch 2.16.0. `scripts/e0_native_reconcile.py` verificó las huellas SHA-256 de los ocho archivos, clasificó las 5.788 llamadas del paso y las comparó con el mapa corregido de 39 plantillas. El resultado está en `e0-nccl-pe-moe-trace-evidence.json`.

**Coincide con el mapa.** El orden de las comunicaciones del avance en TP y EP, el envío de activaciones entre etapas y el tamaño exacto de todos los bloques de parámetros y gradientes de FSDP. `2·L + 1` se observa además de forma directa en la reducción TP de los gradientes de las normalizaciones.

**Falta en el mapa.** El paso real contiene comunicaciones que ninguna plantilla de `PE_moe` recoge:

| Grupo | Comunicación | Sitios lógicos |
|---|---|---|
| TP | Cotangentes de activación, ReduceScatter y AllGather | 13 y 13 |
| TP | Cotangente del latente que entra en `wkv_b`, AllReduce | `L` |
| TP | Gradientes de normalizaciones, `wkv_a` y router, AllReduce | `2·L + 1`, `L`, `L_moe` |
| TP | Entropía cruzada con vocabulario repartido, AllReduce | 3 |
| EP | Cotangentes de Combine y Dispatch | `L_moe` cada uno |
| PP | Cotangente de activación hacia la etapa anterior | `P-1` |

§8.3 ya cuenta los cotangentes de CP en `PE_dense`, y §1.4 cuenta como dos transferencias un intercambio bidireccional con contenidos distintos. Excluir los demás sería incoherente, de modo que las huellas actuales están incompletas y los valores provisionales de E6 no sirven como definitivos. El hueco afecta también a `PE_dense`. Queda por decidir si las llamadas auxiliares (norma global del gradiente, sesgo de expertos, recuentos y negociación del pipeline) entran en la huella; el protocolo no lo dice.

**Límites.** La traza no guarda nombres de módulo ni distribuciones, así que no confirma por sí sola los siete campos. FSDP agrupa parámetros y sus plantillas se confirman en conjunto por tamaño. La traza declara haberse generado con el commit `36da536a2c86` de Planlock, que no está en el repositorio remoto; hay que publicarlo para que la ejecución sea reproducible.

Antes de alquilar las 32 GPU de `PE_dense` hay que completar el mapa y ampliar el trazador para que guarde módulo y distribuciones.

## Protocolo v14

La multiplicidad `2*L+1` aparece como pendiente en tres plantillas de normalización del modelo denso y dos del modelo con expertos. Hay que resolver su representación antes de firmar, comprobar pesos compartidos y validar los siete campos en ambas topologías nativas. La configuración actual reúne secuencias por lote y las puntuaciones de salida se reconstruyen para la pérdida.

El 31 de diciembre de 2026 se enmendó §1.7 con una regla general: la multiplicidad de una plantilla que reúne varias ocurrencias es la suma de sus términos, escrita en una forma canónica única. De ella sale `2·L + 1` en las cinco plantillas de normalización. La enmienda es anterior a la firma y no usó cambios de la población reservada. La primera redacción asignaba también `2·L - L_moe` a la proyección de salida del modelo con expertos. Era un error: partía del mapa archivado, que usa `MoE` y `SharedExperts` como roles, y no de la corrección ya hecha en `docs/E010/INICIO-03.md`. El valor correcto es `2·L`. Siguen pendientes los pesos compartidos y los siete campos en ambas topologías nativas.

Solo al completar las huellas de referencia se podrán calcular los cuatro límites E6 por configuración. Los cocientes de diagnóstico parciales no autorizan cerrar E0 ni etiquetar cambios reales.

## Reproducción sin PyTorch

Desde el repositorio local, con el paquete de evidencias en la carpeta contigua.

```sh
python scripts/e0_gap_inventory.py ../Planlock-datos/paquetes/Planlock-E0-estructural-10.zip
```
