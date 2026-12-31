# Planlock E0 · FSDP2, etapas, expertos y AdamW

El resultado más reciente es fsdp-report.json. La carpeta fs1 contiene un informe por proceso. Los documentos anteriores describen los controles históricos.

## Resultado en CPU

Se comparó el DeepSeek V3 de depuración de TorchTitan con y sin distribución FSDP2. En cada comparación se usó la misma división en dos etapas y dos propietarios de expertos, dos réplicas sincronizadas, cuatro microlotes y tres pasos con entradas sintéticas distintas. Los ocho procesos usaron Gloo. Se aplicó fully_shard a cada bloque y a la raíz de cada etapa en grupos de dos. Los expertos se dividieron explícitamente antes de FSDP y se usó el distribuidor de TorchTitan. La atención se adaptó a SDPA.

| Etapa | Elementos de parámetros locales sin FSDP | Con FSDP |
|---|---:|---:|
| Primera | 14.343.168 | 7.171.584 |
| Segunda | 14.738.688 | 7.369.344 |

Cada cifra corresponde a un proceso y solo a los pesos propios de su etapa después del reparto de expertos. Se verificó la distribución Shard(0) de gradientes, pesos y momentos de AdamW. La prueba mantiene copias adicionales de referencia. No se midieron consumo máximo de memoria, rendimiento ni ahorro en GPU.

En los tres pasos la diferencia absoluta máxima entre FSDP y su control contemporáneo fue cero en las puntuaciones de salida, gradientes, pesos actualizados y momentos. La ejecución con FSDP usa AdamW fusionado. El control usa AdamW sin fusionar y sincroniza los gradientes explícitamente, primero entre réplicas y después entre propietarios para los pesos compartidos. El comparador contrasta cada fragmento con la porción correspondiente del tensor del control. En el primer paso se contrastan también los gradientes con el modelo completo sin partición de etapas ni expertos. El máximo absoluto de esa segunda comparación fue 5,96 × 10⁻⁸. Tolerancias relativa 2e-5 y absoluta 2e-6.

Las pérdidas medias fueron 8,090767, 8,133563 y 8,152633. Frente a la fase 07, que sumaba en otro orden, la diferencia máxima entre pérdidas medias fue inferior a 2,4 × 10⁻⁷. Las entradas son aleatorias. El ensayo no mide convergencia.

## Auditoría y reproducción

Desde Planlock, con Python 3.12, la auditoría sin PyTorch lee las huellas y los errores registrados. La comprobación de los tensores completos requiere repetir el entrenamiento.

```sh
python scripts/e0_fsdp_audit.py ../fs1
python -m unittest discover -s tests
```

Para regenerar la evidencia se usaron PyTorch 2.16 CPU, TorchTitan 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6 y sus dependencias. Se necesita un destino nuevo fuera del proyecto.

```sh
python scripts/e0_fsdp.py ../../titan ../../nuevo-08
python scripts/e0_fsdp_audit.py ../../nuevo-08
```

El auditor contrasta la continuidad de cada fragmento y la igualdad de las copias de pesos compartidos entre propietarios de expertos. Dos fragmentos complementarios de FSDP contienen valores distintos. La comparación numérica de cada fragmento con su control se realiza durante la ejecución.

## Límites

El eje TP figura en la malla, pero aún no se ha aplicado el paralelismo tensorial nativo simultáneamente. La reducción entre propietarios de expertos sigue siendo explícita. Quedan la conciliación de las rutas reales con las plantillas y la evaluación definitiva de E6. E0 permanece abierto. La población ciega no se utilizó.
