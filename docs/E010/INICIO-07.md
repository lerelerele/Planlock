# Planlock E0 · Réplicas sincronizadas y AdamW

El resumen actual es train-report.json. Los ocho registros están en train1. Las carpetas anteriores son controles históricos.

## Resultado

Se ejecutaron tres pasos de entrenamiento con lotes sintéticos diferentes del DeepSeek V3 de depuración de seis capas de TorchTitan. Cada paso incluyó cálculo hacia delante, retropropagación, sincronización y actualización. Las huellas de pesos, gradientes y ambos momentos de AdamW coincidieron entre los procesos que compartían cada parámetro. Se comprobó que los 83 tensores lógicos cambiaron en cada paso y que los pesos finales se usaron al comenzar el siguiente.

| Paso | Pérdida media | Asignaciones a expertos | Discrepancias entre réplicas |
|---|---:|---:|---:|
| 1 | 8,090767 | 7.680 | 0 |
| 2 | 8,133563 | 7.680 | 0 |
| 3 | 8,152632 | 7.680 | 0 |

No se evaluó convergencia. Los lotes y los pesos iniciales son aleatorios.

## Condiciones y controles

Se usaron ocho procesos de CPU con Gloo, dos etapas 1F1B, dos propietarios de expertos por etapa y dos réplicas. Cada paso tiene cuatro microlotes por réplica. Cada propietario aporta dos secuencias de 16 posiciones por microlote. El distribuidor de TorchTitan dirige cada token a tres de ocho expertos en cinco capas. Los parámetros se almacenan en FP32, el cálculo agrupado de expertos usa BF16 y se usa SDPA.

Las contribuciones de los parámetros compartidos se sumaron primero entre propietarios y luego entre réplicas. Para cada experto la retropropagación ya incluía ambos orígenes, por lo que solo se sumó entre réplicas. Se dividió por cuatro en ambos casos. Una comprobación independiente reunió las contribuciones anteriores a la suma y calculó la media en FP64. La diferencia máxima al comparar en FP32 fue 9,32 × 10⁻¹⁰ o menor.

En el primer paso se contrastaron además los gradientes con los del modelo sin dividir, agregados entre réplicas. La diferencia absoluta máxima fue 5,97 × 10⁻⁸ o menor. En los tres pasos AdamW fusionado coincidió con AdamW sin fusionar al recibir los mismos gradientes. Se usaron lr 0,0001, betas 0,9 y 0,999, epsilon 10⁻⁸ y decaimiento 0,01 como parámetros de esta prueba. Se verificaron los pesos y ambos momentos, además del contador de pasos durante la ejecución. Los registros guardan huellas y resúmenes numéricos. Para repetir las comparaciones de tensores hay que regenerar el ensayo.

## Reproducción

Desde la carpeta Planlock con Python 3.12 se pueden auditar los registros sin GPU ni PyTorch.

```sh
python scripts/e0_train_audit.py ../train1
python -m unittest discover -s tests
```

Para regenerarlos hace falta TorchTitan 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6 con sus dependencias y PyTorch con Gloo y AdamW fusionado para CPU. El entorno probado usa PyTorch 2.16 CPU. Elegir un directorio de salida nuevo.

```sh
python scripts/e0_train.py ../../titan ../../nuevo-07
python scripts/e0_train_audit.py ../../nuevo-07
```

La distribución de pesos de expertos y la sincronización son explícitas. Las comunicaciones adicionales de control no constituyen una traza de rendimiento. Faltan la integración nativa de TP y FSDP, la conciliación completa de las rutas y el cierre de E6. E0 permanece abierto. No se usaron los cambios de código reservados para el ensayo ciego.
