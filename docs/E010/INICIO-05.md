# Planlock E0 · Planificación nativa de PyTorch

La evidencia principal está en schedule3 y schedule-report.json. El experimento anterior con planificación manual permanece en pp1 como antecedente. El mapa de 67 plantillas sigue siendo provisional.

## Resultados

Dos procesos locales Gloo ejecutaron los modelos de depuración de seis capas de TorchTitan 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6, pesos aleatorios con semilla 42, atención SDPA y FP32. Cada lote contiene ocho secuencias de 16 posiciones. Las semillas 741 y 742 cambian las entradas. Se aplicó la partición del manifiesto mediante PipelineStage y envoltorios locales de módulos, indicando las formas de entrada y salida. Se comparó cada ejecución con el modelo completo en un proceso, tanto con idénticos microlotes como con el lote entero.

| Modelo | Planificador | Etapas | Microlotes | Comparaciones con microlotes idénticos |
|---|---|---:|---|---:|
| Llama | Interleaved1F1B | 4 | 2, 4 y 8 | 6 de 6 exactas |
| DeepSeek | 1F1B | 2 | 2, 4 y 8 | 6 de 6 exactas |

Las puntuaciones de salida y los gradientes de 45 tensores de Llama y 83 de DeepSeek tuvieron diferencia absoluta máxima cero respecto al control con microlotes idénticos. En DeepSeek se compararon los conjuntos de tres expertos por token en las cinco capas con expertos. Las asignaciones se mantuvieron. Los expertos se ejecutan localmente dentro de cada etapa.

## Diferencias frente al lote entero

Se mantuvieron las tolerancias relativa 2e-5 y absoluta 2e-6. Cada ejecución compara 262.144 puntuaciones. En Llama ninguna superó el límite. En DeepSeek las cantidades fuera de tolerancia fueron las siguientes.

| Semilla | 2 microlotes | 4 microlotes | 8 microlotes |
|---|---:|---:|---:|
| 741 | 0 | 94 | 94 |
| 742 | 0 | 74 | 41 |

La diferencia absoluta máxima fue 1,08034 × 10⁻⁵ o menos. La ejecución local con los mismos microlotes reprodujo estas diferencias. El cálculo con distintas formas de lote merece estudiarse por separado. No se ha aislado una operación concreta como causa. Ningún gradiente excedió la tolerancia y no cambió el token de máxima puntuación. El control de pérdida también pasó.

## Reproducción

Desde Planlock con Python 3.12. La auditoría comprueba los resúmenes guardados, el orden y recuento de las trazas, las etapas y la cobertura de gradientes. Los archivos no contienen los tensores completos.

```sh
python scripts/e0_schedule_audit.py ../schedule3
python -m unittest discover -s tests
```

Para repetir el ensayo con PyTorch 2.16 CPU, Gloo, TorchTitan y sus dependencias, usar un directorio externo nuevo.

```sh
python scripts/e0_schedule.py ../../titan ../../nuevo-05
python scripts/e0_schedule_audit.py ../../nuevo-05
```

La auditoría exige diferencia cero frente a los mismos microlotes como control de reproducción local. Otra plataforma puede tener redondeos distintos. Se utilizó ejecución en CPU y dos procesos sin actualización del optimizador. Queda por integrar el paralelismo de etapas con la distribución de expertos, parámetros, tensores y contexto de las configuraciones completas. E0 permanece abierto. No se consultó la muestra ciega.
