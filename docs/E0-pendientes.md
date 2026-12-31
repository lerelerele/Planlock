# E0 · Inventario de las comprobaciones pendientes

El análisis se limita al paquete sintético E0.10. La muestra ciega permanece cerrada. La medición de memoria E0.13 y la referencia de inferencia E0.17 no intervienen en el estudio de estabilidad.

## Grupos de proceso del ensayo sintético

**Repetición en Windows completada el 31 de diciembre de 2026.** El [informe de A1](E010/A1-Windows.md) recoge los tres pasos de ocho procesos con captura y sin ella en dos órdenes. Se identificaron los 7.304 registros observados, incluidos los 2.888 pendientes, con coincidencia de las huellas de entrenamiento de E0.10. La comprobación de la topología nativa sigue pendiente.

### Situación anterior a la repetición

De los 7.304 eventos locales de participantes de `vocab4`, 3.216 están etiquetados como TP, 1.200 como EP y 2.888 carecen de grupo identificado. En el avance se contrastaron en detalle 1.344 eventos. No se ha validado el paso completo.

| Operación sin grupo identificado | Registros |
|---|---:|
| AllGather | 1.980 |
| ReduceScatter | 396 |
| AllReduce | 304 |
| Envío | 104 |
| Recepción | 104 |

**Actualización del 31 de diciembre de 2026.** `scripts/e0_vocab.py` registra ahora todos los grupos de proceso que crea cada rango, con su nombre c10d, la malla unidimensional a la que pertenecen y sus miembros globales, y resuelve el grupo en las dos familias de llamadas. Antes solo se leía en las llamadas funcionales. Cada evento guarda además `group_name` y `members`. En una ejecución de comprobación en Linux con PyTorch 2.16.0 y Gloo, los 2.456 eventos del primer paso quedaron identificados en los ocho rangos, con 792 de FSDP, 1.168 de TP, 400 de EP y 96 de PP. Los AllGather y ReduceScatter antes pendientes pertenecen al grupo FSDP. En ese equipo el control numérico entre el calendario fragmentado y el de serie superó la tolerancia absoluta de 2e-6 en el segundo paso (hasta 3,9e-6), de modo que los pasos 2 y 3 no se completaron. La tolerancia no se ha modificado. El ensayo posterior en Windows permitió regenerar `vocab4`, `vocab5` y `vocab-report.json` con los tres pasos. Sigue sin validarse la traza nativa.

Para la ejecución nativa, `scripts/e0_native_trace.py` lanza el entrenador sin modificar de la revisión fijada y guarda por rango los grupos y todas las colectivas. Intercepta las llamadas en los métodos del grupo de proceso y en los operadores funcionales, sin modo de despacho. Un ensayo en CPU con Gloo de `PE_moe` completó un paso con 6.156 llamadas, ninguna sin grupo. El ensayo sustituye el núcleo de atención y no es evidencia. El modo de despacho usado en E0.10 no ve las colectivas que DTensor emite desde su propio gestor ni las de la retropropagación de las colectivas funcionales, de modo que los 7.304 registros son una cota inferior. Falta ejecutar la traza con NCCL en 8 y 32 GPU y conciliar las plantillas con ella. Las órdenes están en `REPRODUCIBILITY.md`.

La primera tarea era registrar el grupo y sus miembros al crear los grupos de proceso y cruzarlos con la llamada observada. Los AllGather y ReduceScatter suman 2.376 registros, el 82,27 % de los pendientes. El tipo y la forma del tensor por sí solos no identifican una malla.

## Protocolo v14

La multiplicidad `2*L+1` aparece como pendiente en tres plantillas de normalización del modelo denso y dos del modelo con expertos. Hay que resolver su representación antes de firmar, comprobar pesos compartidos y validar los siete campos en ambas topologías nativas. La configuración actual reúne secuencias por lote y las puntuaciones de salida se reconstruyen para la pérdida.

El 31 de diciembre de 2026 se enmendó §1.7 con una regla general: la multiplicidad de una plantilla que reúne varias ocurrencias es la suma de sus términos, escrita en una forma canónica única. De ella salen `2·L + 1` en las cinco plantillas de normalización y `2·L - L_moe` en la proyección de salida del modelo con expertos. La enmienda es anterior a la firma y no usó cambios de la población reservada. La asignación de esas dos expresiones queda condicionada a que la traza nativa confirme los mismos consumidores y distribuciones. Siguen pendientes los pesos compartidos y los siete campos en ambas topologías nativas.

Solo al completar las huellas de referencia se podrán calcular los cuatro límites E6 por configuración. Los cocientes de diagnóstico parciales no autorizan cerrar E0 ni etiquetar cambios reales.

## Reproducción sin PyTorch

Desde el repositorio local, con el paquete de evidencias en la carpeta contigua.

```sh
python scripts/e0_gap_inventory.py ../Planlock-datos/paquetes/Planlock-E0-estructural-10.zip
```
