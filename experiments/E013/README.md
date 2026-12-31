# Planlock E0.13 · Comparación de retención y recálculo

Esta fase explora la carga de E0.12. Mantiene el modelo sintético de 28.342.016 parámetros en FP32, 10 bloques, 64 posiciones, dos muestras por proceso, AdamW, FSDP2 y vocabulario partido entre dos procesos. Los expertos se evalúan en cada dispositivo. La selección de expertos no reparte los expertos entre GPU.

## Qué se compara

| Clave | Bloques retenidos | Bloques recalculados | Finalidad |
|---|---|---|---|
| base | Ninguno | Ninguno | Referencia |
| early | 1–5 | Ninguno | Regla inicial usando cinco bloques del mismo tamaño |
| late | 5–9 | Ninguno | Efecto de mover la retención al final |
| replay | Ninguno | 0–6 | Coste del recálculo aislado |
| compact | 5–9 | 0–6 | Propuesta de Planlock E0.12 |
| light | 8–9 | Ninguno | Alternativa ligera |
| torch_match | 5–9 | 0–6 | Misma política escrita manualmente |
| tail_r1 a tail_r6 | 5–9 | Primeros 1 a 6 | Barrido del número de bloques que se recalculan |
| mixed | 0 y 7–9 | Ninguno | Incluye el bloque denso inicial, más grande |

La última fila consume parte del mismo presupuesto máximo. No gasta los mismos bytes que las dos reglas manuales de cinco bloques. El prefijo se recalcula por completo dentro del bloque para evitar repetir las comunicaciones de FSDP.

## Cómo usarlo

En Kaggle, selecciona dos T4 y ejecuta el cuaderno autocontenido `Planlock-E013-Kaggle.ipynb`. La prueba completa arranca 28 parejas de procesos, una por configuración y ronda. Conserva el ZIP que genera, incluso si hay un error. En terminal, desde este directorio y usando destinos nuevos fuera del repositorio, se emplean los siguientes comandos.

```sh
python -m unittest test_matrix
python run13.py ../../../Planlock-datos/otra_cpu --cpu --sweep --rounds 1
python run13.py ../../../Planlock-datos/otra_gpu --sweep
python report13.py ../../../Planlock-datos/otra_gpu
```

El auditor usa Python estándar y los módulos contiguos de E012. Para entrenar se necesita PyTorch. El seguimiento de CPU se ensayó con PyTorch 2.16.0+cpu y Gloo. CUDA requiere dos GPU y NCCL. El cuaderno integra los módulos de E012 que necesita y se reconstruye con `make_notebook.py`.

## Interpretación

- El orden de cada primera ronda se sortea con una semilla reproducible. Una segunda ronda lo invierte. Cambian los lotes entre rondas, pero se usan los mismos pesos iniciales y lotes entre alternativas de cada ronda.
- Se contrasta el inventario de colectivas FSDP en un paso instrumentado y la secuencia de TP con el control. Se exige igualdad de salidas y pérdidas en cada paso y de huellas de pesos, gradientes y momentos de AdamW en tres puntos.
- Se compara cada proceso contra su control. Si supera cualquier máximo protegido, la opción queda fuera. En CPU se usan el total y el incremento de almacenamiento de tensores bajo MemTracker. En GPU se usan el máximo al arranque, el máximo asignado en pasos medidos y el incremento por paso. La reserva se informa aparte.
- `min_tested_replay` es el menor número entre los prefijos ensayados que respeta el presupuesto al retener cinco bloques finales. Para siete se exige que también pase la repetición manual de la misma política. Si el campo es nulo, ninguna opción probada cumple.
- `frontier` contiene opciones viables que ninguna otra supera simultáneamente en tiempo y pico total. Es un diagnóstico exploratorio. Los tiempos son medianas de los procesos más lentos en cada paso. No registrar una victoria por diferencias de tiempo entre dos ejecuciones de la misma política.
- El selector original se ejecuta al preparar el plan, fuera del entrenamiento. Se mide 50 veces con el inventario ya construido. La comparación con PyTorch manual repite exactamente las mismas instrucciones del entrenador. Permite estimar la variación de ejecución.
- Los errores de memoria y de ejecución quedan en `failure.json` cuando falla el trabajador. Se detiene la prueba y se conserva el registro. La ausencia de una configuración invalida la comparación completa.

Para E0.14 se deben fijar las políticas antes de otro conjunto de sesiones. El resultado actual no activa recomendaciones automáticas ni cierra el estudio ciego.
