# Planlock E0 · Paralelismo tensorial integrado

El resumen principal es tp-trace-report.json. La prueba se hizo con el DeepSeek V3 de depuración de seis capas de TorchTitan, ocho procesos CPU con Gloo, dos etapas 1F1B, cuatro microlotes y tres pasos con AdamW. Los dos propietarios de expertos de cada etapa forman también la pareja TP. Se usan dos réplicas para FSDP2.

## Alcance

Se aplicó parallelize_module de PyTorch a las matrices w1, w2 y w3 de la rama densa o compartida de cada capa y a wq, wkv_b y wo de atención. En total son 36 matrices de los 83 tensores lógicos. El reparto de expertos es explícito y usa el distribuidor de TorchTitan. La atención usa SDPA y reúne entradas por lote para mantener separadas las secuencias causales. La rama de posición rotatoria usa una reducción explícita de gradientes. El modelo conserva partes replicadas, entre ellas la tabla de entrada y la proyección final. No se ejecutó el plan nativo completo del entrenador.

| Elementos locales por proceso | Etapa inicial | Etapa final |
|---|---:|---:|
| Fase 08, sin TP | 7.171.584 | 7.369.344 |
| TP en las ramas de avance | 6.778.368 | 7.074.432 |
| TP también en atención | 4.222.464 | 4.518.528 |

Son pesos locales entre pasos. La prueba conserva copias de control y no mide el máximo de memoria ni el rendimiento de GPU.

## Controles y límites

- tp1 activa TP en 18 matrices de las ramas de avance. tp2 añade las 18 de atención. tp3 repite tp2 con captura de eventos.
- Cada variante incluye una comparación con la misma distribución TP, los mismos datos y el mismo reparto de expertos sin FSDP. Frente a este control hubo diferencia máxima cero en salidas, gradientes, pesos y momentos en los tres pasos.
- En el primer paso se contrastó también con un modelo sin TP. Para tp3 hubo 127 puntuaciones de 1.048.576 fuera de la tolerancia relativa 2e-5 y absoluta 2e-6, con diferencia máxima 9,12 × 10⁻⁶. El token de mayor puntuación y los conjuntos de expertos elegidos coincidieron. El gradiente de referencia del lote conjunto dio una diferencia máxima de 7,46 × 10⁻⁸ o menos.
- Se registraron 48 eventos por proceso y paso durante el avance de las ramas de atención y avance. El auditor contrasta tres reglas candidatas de candidate03.json y un patrón específico para esta configuración. Verifica grupo, operación, módulo, forma y bytes de entrada. El patrón se preparó durante el desarrollo y se ajustó a FP32. No constituye una prueba ciega ni una verificación de los siete campos. Los 1.152 registros suman 54 MiB de entradas lógicas, contando a cada participante. No representan tráfico físico.
- PyTorch avisó de vistas devueltas por módulos FSDP. La ruta ensayada no realiza sumas residuales en el sitio sobre esas vistas. Si se cambiase a operaciones in situ habría que volver a comprobar la retropropagación. El autocast FP32 de CPU se desactivó y los productos agrupados de los expertos usan BF16 internamente.

## Reproducción

Desde Planlock con Python 3.12. Los registros permiten auditar huellas y resúmenes sin instalar PyTorch.

```sh
python scripts/e0_tp_compare.py ..
python scripts/e0_tp_audit.py ../tp1
python scripts/e0_tp_audit.py ../tp2 --attention
python -m unittest discover -s tests
```

Para repetir los cálculos completos se necesitan PyTorch 2.16 CPU con Gloo y TorchTitan en 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6 con sus dependencias. Usar destinos nuevos y copiar candidate03.json en el directorio nuevo.

```sh
python scripts/e0_tp_ffn.py ../../titan ../../nuevo/tp1
python scripts/e0_tp_untraced.py ../../titan ../../nuevo/tp2
python scripts/e0_tp_train.py ../../titan ../../nuevo/tp3
python scripts/e0_tp_compare.py ../../nuevo
```

E0 sigue abierto. Quedan la ruta de entrada y salida, la comprobación de las demás comunicaciones y la conciliación con las configuraciones completas del protocolo. La muestra ciega permanece intacta.
