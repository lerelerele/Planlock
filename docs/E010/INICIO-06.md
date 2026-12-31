# Planlock E0 · Etapas y expertos combinados

El informe pp-ep-report.json agrega los ocho registros de ppep2. Se ejecutó el DeepSeek V3 de depuración de TorchTitan, con seis capas y pesos aleatorios, en ocho procesos Gloo de CPU. Se usaron dos réplicas independientes con entradas distintas. Cada una tiene dos etapas de pipeline y dos procesos por etapa, cada proceso con cuatro de los ocho expertos de cada capa enrutada. No hay sincronización entre réplicas.

## Método

Se utilizó Schedule1F1B con cuatro microlotes por réplica y la partición de capas del manifiesto. Se conectó AllToAllTokenDispatcher a la malla de expertos y se dividieron manualmente los pesos reales de GroupedExperts por el eje de expertos. Se mantuvieron el enrutador, los expertos compartidos y las operaciones de TorchTitan. Cada proceso conservó además una copia del modelo completo para calcular las referencias locales. Se adaptó la atención a SDPA en CPU. El modelo usa parámetros FP32 y los productos agrupados de los expertos usan BF16 internamente. PyTorch avisó de que desactivaba el autocast de FP32 en CPU.

## Controles

Cada proceso recibe dos secuencias de 16 posiciones por microlote. En la referencia conjunta se procesan las cuatro secuencias juntas en cada microlote. Los gradientes de parámetros replicados se suman por pareja. Los expertos reciben las contribuciones de ambos procesos en el intercambio. Se divide por dos para comparar con la pérdida media conjunta. Se contrastan las porciones de pesos de expertos correspondientes a cada propietario.

- Las 7.680 asignaciones proceden de 512 posiciones, cinco capas y tres expertos seleccionados por posición. Coincidieron los conjuntos de expertos por token y los histogramas por propietario.
- Las 1.048.576 puntuaciones coincidieron exactamente con el modelo local ejecutado sobre las mismas entradas y con idéntico tamaño de microlote.
- Frente al lote conjunto, 222 puntuaciones excedieron las tolerancias relativa 2e-5 y absoluta 2e-6. El error máximo fue 1,081 × 10⁻⁵ o menos. El control local reprodujo esas diferencias. El token de mayor puntuación coincidió en las 512 posiciones.
- Ningún gradiente excedió la tolerancia frente a la referencia conjunta. El error máximo fue 1,193 × 10⁻⁷ o menos. Se comprobaron los 83 tensores lógicos por réplica.

Los registros de llamadas corresponden a métodos del distribuidor, no a paquetes físicos. El auditor verifica orden, recuentos, particiones, histogramas y resúmenes numéricos. Los tensores completos no se incluyen en el ZIP.

## Reproducción

Desde Planlock con Python 3.12 se pueden auditar los registros sin PyTorch.

```sh
python scripts/e0_pp_ep_audit.py ../ppep2
python -m unittest discover -s tests
```

Para regenerar los registros se requiere TorchTitan en 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6 con sus dependencias y PyTorch con Gloo. Se probó 2.16 CPU. Usar un destino nuevo fuera del proyecto.

```sh
python scripts/e0_pp_ep.py ../../titan ../../nuevo-06
python scripts/e0_pp_ep_audit.py ../../nuevo-06
```

## Decisión

Mantener E0 abierto. Se probó el paso hacia delante y la retropropagación. Queda sincronizar las dos réplicas, validar el paso del optimizador e integrar la distribución nativa de tensores y parámetros. La malla contiene esos ejes, pero su presencia no demuestra que esas políticas estén aplicadas. No se midió velocidad de GPU ni se abrió la muestra ciega.
