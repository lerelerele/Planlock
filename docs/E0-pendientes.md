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

La primera tarea es registrar el grupo y sus miembros al crear los grupos de proceso y cruzarlos con la llamada observada. Los AllGather y ReduceScatter suman 2.376 registros, el 82,27 % de los pendientes. El tipo y la forma del tensor por sí solos no identifican una malla.

## Protocolo v14

La multiplicidad `2*L+1` aparece como pendiente en tres plantillas de normalización del modelo denso y dos del modelo con expertos. Hay que resolver su representación antes de firmar, comprobar pesos compartidos y validar los siete campos en ambas topologías nativas. La configuración actual reúne secuencias por lote y las puntuaciones de salida se reconstruyen para la pérdida.

Solo al completar las huellas de referencia se podrán calcular los cuatro límites E6 por configuración. Los cocientes de diagnóstico parciales no autorizan cerrar E0 ni etiquetar cambios reales.

## Reproducción sin PyTorch

Desde el repositorio local, con el paquete de evidencias en la carpeta contigua.

```sh
python scripts/e0_gap_inventory.py ../Planlock-datos/paquetes/Planlock-E0-estructural-10.zip
```
