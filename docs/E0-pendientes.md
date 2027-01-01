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

Para la ejecución nativa, `scripts/e0_native_trace.py` lanza el entrenador sin modificar de la revisión fijada y guarda por rango los grupos y todas las colectivas. Intercepta las llamadas en los métodos del grupo de proceso y en los operadores funcionales, sin modo de despacho. Un ensayo en CPU con Gloo de `PE_moe` completó un paso con 6.156 llamadas, ninguna sin grupo. El ensayo sustituye el núcleo de atención y no es evidencia. El modo de despacho usado en E0.10 no ve las colectivas que DTensor emite desde su propio gestor ni las de la retropropagación de las colectivas funcionales, de modo que los 7.304 registros son una cota inferior. La traza con NCCL de `PE_moe` en 8 GPU ya está conciliada (sección siguiente). Falta la de `PE_dense` en 32 GPU. Las órdenes están en `REPRODUCIBILITY.md`.

La primera tarea era registrar el grupo y sus miembros al crear los grupos de proceso y cruzarlos con la llamada observada. Los AllGather y ReduceScatter suman 2.376 registros, el 82,27 % de los pendientes. El tipo y la forma del tensor por sí solos no identifican una malla.

## Traza nativa de `PE_moe`

El 31 de diciembre de 2026 se ejecutó un paso en ocho GPU con NCCL 2.32.3 y PyTorch 2.16.0. `scripts/e0_native_reconcile.py` verificó las huellas SHA-256 de los ocho archivos, clasificó las 5.788 llamadas del paso y las comparó con el mapa corregido de 39 plantillas. El resultado está en `e0-nccl-pe-moe-trace-evidence.json`.

**Coincide con el mapa.** El orden de las comunicaciones del avance en TP y EP, el envío de activaciones entre etapas y el tamaño exacto de todos los bloques de parámetros y gradientes de FSDP. `2·L + 1` se observa además de forma directa en la reducción TP de los gradientes de las normalizaciones.

**Faltaba en el mapa archivado.** El paso real contiene comunicaciones que ninguna de sus plantillas de `PE_moe` recoge (ya añadidas, ver la sección siguiente):

| Grupo | Comunicación | Sitios lógicos |
|---|---|---|
| TP | Cotangentes de activación, ReduceScatter y AllGather | 13 y 13 |
| TP | Cotangente del latente que entra en `wkv_b`, AllReduce | `L` |
| TP | Gradientes de normalizaciones, `wkv_a` y router, AllReduce | `2·L + 1`, `L`, `L_moe` |
| TP | Entropía cruzada con vocabulario repartido, AllReduce | 3 |
| EP | Cotangentes de Combine y Dispatch | `L_moe` cada uno |
| PP | Cotangente de activación hacia la etapa anterior | `P-1` |

§8.3 ya cuenta los cotangentes de CP en `PE_dense`, y §1.4 cuenta como dos transferencias un intercambio bidireccional con contenidos distintos. Excluir los demás sería incoherente, de modo que las huellas archivadas estaban incompletas. El hueco afectaba también a `PE_dense`.

**Límites.** La traza no guarda nombres de módulo ni distribuciones, así que no confirma por sí sola los siete campos. FSDP agrupa parámetros y sus plantillas se confirman en conjunto por tamaño. La traza se generó con el commit `36da536a2c86` (esquema 2), que ya forma parte del historial de esta rama.

## Mapa completo

`scripts/e0_complete_map.py` parte del mapa archivado, que no cambia, y genera `e0-fingerprint-candidate.json`: 37 plantillas en `PE_dense` y 54 en `PE_moe`. Añade los cotangentes de activación, las reducciones TP de gradientes y los tres AllReduce de la pérdida. Los cotangentes salen de una sola regla: se cruza la misma frontera al revés, con los roles intercambiados y `Replicate` por `Partial(Sum)`. Aplicada a CP, la regla devuelve la plantilla que v14 ya tenía.

También corrige los `ReduceScatter` de gradiente de `PE_dense`. El extractor los daba por replicados en `dp_r` cuando el `AllReduce` siguiente sobre `dp_r` los recibe parciales.

El lanzador conserva la comprobación previa de NCCL y el auditor estricto de `36da536a2c86`, que acepta los esquemas 2 y 3 y rechaza una traza del 3 sin contexto. El trazador (esquema 3) guarda ahora el módulo, las distribuciones DTensor, los parámetros de cada bloque FSDP y el sentido de cada envío del pipeline. `scripts/e0_template_reconcile.py` contrasta con el mapa cada llamada del paso. Resultados en CPU con Gloo, que no son evidencia:

| Ensayo | Resultado |
|---|---|
| `PE_dense`, 16 procesos con `dp_r=2` y `dp_s=1` | Todas las plantillas coinciden |
| `PE_dense`, 16 procesos con `dp_r=1` y `dp_s=2` | Coincide todo salvo `dp_r`, que ahí no existe |
| `PE_moe`, 8 procesos | Coincide todo salvo un punto de `kv_norm` |

En ese punto CPU y NCCL difieren. Con NCCL se reduce el cotangente que sale de `wkv_b` hacia `kv_norm`; en CPU, el gradiente del peso de `kv_norm`. El mapa sigue a la traza NCCL. El contraste no comprueba las distribuciones sobre `dp_r`, `dp_s` y `cp` de cada plantilla, solo el grupo que comunica.

E6 provisional sobre el mapa completo, por debajo de los cuatro límites:

| Criterio | `PE_dense` | `PE_moe` |
|---|---:|---:|
| E6a, transiciones desconocidas | 0/37 | 0/54 |
| E6b, ambos roles opacos | 2/37 | 3/54 |
| E6c, roles opacos | 9/74 | 12/108 |
| E6d, ejes opacos | 3/84 | 3/115 |

**Reglas aplicadas.** El 31 de diciembre de 2026 se añadieron al protocolo tres reglas que faltaban, antes de la firma y sin consultar ningún cambio de la población:

1. **Bifurcación (§1.3.4).** Una comunicación compartida por operadores de roles distintos toma el primer rol conocido en orden alfabético. La entrada de MLA pasa de `Attention` a `ColLinear` y se une a las entradas de FFN con multiplicidad `2·L`. Lo mismo ocurre con su cotangente.
2. **Trozos de la pérdida (§1.8 Q2).** Colapsan como los microbatches.
3. **Comunicaciones auxiliares (§1.8).** Una lista cerrada queda fuera de la huella. Un cambio que solo toque esas llamadas da `delta = ∅`. El sesgo de expertos **sí** entra, porque modifica el estado del modelo: son dos plantillas de `PE_moe` con multiplicidad `L_moe`, sobre TP y sobre los datos.

**Traza nativa contrastada.** El 31 de diciembre de 2026 se repitió `PE_moe` en ocho GPU con el trazador nuevo, desde el commit `0d2e31c7ab73` (imagen Docker, PR 7). El auditor la aceptó sin problemas, con 6.336 llamadas y ninguna sin grupo. Las 54 plantillas coinciden con las multiplicidades del mapa y no queda ninguna llamada del paso sin explicar, incluida la reducción previa a `kv_norm`. El resultado está en `e0-nccl-pe-moe-template-evidence.json`.

El contraste tiene límites. Algunas plantillas comparten grupo, roles y tamaño numérico, de modo que las 54 se comprueban como 51 claves. Los módulos y las distribuciones sobre TP se observan; los roles se deducen del módulo, y las distribuciones sobre los demás ejes, del grupo que comunica. Falta la misma traza de `PE_dense` en 32 GPU.

## Protocolo v14

La multiplicidad `2*L+1` aparece como pendiente en tres plantillas de normalización del modelo denso y dos del modelo con expertos. Hay que resolver su representación antes de firmar, comprobar pesos compartidos y validar los siete campos en ambas topologías nativas. La configuración actual reúne secuencias por lote y las puntuaciones de salida se reconstruyen para la pérdida.

El 31 de diciembre de 2026 se enmendó §1.7 con una regla general: la multiplicidad de una plantilla que reúne varias ocurrencias es la suma de sus términos, escrita en una forma canónica única. De ella sale `2·L + 1` en las cinco plantillas de normalización. La enmienda es anterior a la firma y no usó cambios de la población reservada. La primera redacción asignaba también `2·L - L_moe` a la proyección de salida del modelo con expertos. Era un error: partía del mapa archivado, que usa `MoE` y `SharedExperts` como roles, y no de la corrección ya hecha en `docs/E010/INICIO-03.md`. El valor correcto es `2·L`. Siguen pendientes los pesos compartidos y los siete campos en ambas topologías nativas.

Solo al completar las huellas de referencia se podrán calcular los cuatro límites E6 por configuración. Los cocientes de diagnóstico parciales no autorizan cerrar E0 ni etiquetar cambios reales.

## Reproducción sin PyTorch

Desde el repositorio local, con el paquete de evidencias en la carpeta contigua.

```sh
python scripts/e0_gap_inventory.py ../Planlock-datos/paquetes/Planlock-E0-estructural-10.zip
```
