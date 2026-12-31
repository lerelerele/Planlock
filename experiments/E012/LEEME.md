# Planlock E0.12 · Reducir el pico de memoria

Este paquete corrige la retención de pesos del ensayo E0.11. Incluye la implementación, la comparación en CPU de tamaño completo y un cuaderno para volver a calibrar en dos GPU. No hace falta instalar los scripts para usar el cuaderno.

## Qué ocurrió en Kaggle

En cada una de las 12 parejas de cada Tesla T4, la versión anterior pasó de 100.905.984 a 154.709.504 bytes adicionales durante el paso. La diferencia de 53.803.520 bytes coincide con cinco grupos de parámetros de 10.760.704 bytes por bloque. El incremento era del 53,32 % **sobre el pico adicional del paso**. Ese porcentaje no expresa el crecimiento de toda la VRAM. Los datos se pueden revisar en `e011-gpu.json` o reproducir con el ZIP original.

```sh
python diagnose_e011.py Planlock-E011-6mou_bqs.zip
```

## Corrección

El selector original limita los bytes de pesos que puede retener. Esa cifra no contempla cuánto tiempo coinciden pesos completos, activaciones, gradientes y buffers de comunicación. En este decodificador secuencial, retener un bloque del final acorta el intervalo entre el uso de sus pesos en el avance y en la retropropagación. El cambio se limita a bloques de igual tamaño, estructura de comunicaciones y coste en el inventario de esta carga.

| Opción | Bloques retenidos | Activaciones recalculadas | Objetivo |
|---|---|---|---|
| base | Ninguno | Ninguna | Referencia y retorno seguro |
| legacy | 1 a 5 | Ninguna | Reproducir la selección de E0.11 solo en CPU |
| compact | 5 a 9 | Bloques 0 a 6 | Evitar las cinco llamadas originales liberando activaciones |
| light | 8 y 9 | Ninguna | Evitar dos llamadas sin añadir recálculo |

La función `proposals` usa Planlock v7 para fijar el presupuesto y resolver la selección anterior. Solo cambia el desempate cuando los bloques son equivalentes para ese objetivo. La variante compacta aplica el checkpoint de activaciones **dentro** de la unidad FSDP. No envuelve la comunicación en el recálculo. Se mantiene FP32, el modelo de 28.342.016 parámetros, dos muestras de 64 tokens por proceso y el optimizador AdamW. El modelo no lleva dropout. Es una prueba con expertos evaluados en cada dispositivo y ponderación de dos entre cuatro, sin paralelismo de expertos ni de etapas.

## Resultado local

| Variante | Pico adicional (MiB) | Pico total de tensores (MiB) | Llamadas FSDP | Mediana por paso (ms) |
|---|---:|---:|---:|---:|
| base | 103,52 | 265,69 | 32 | 2546,99 |
| legacy | 154,83 | 317,00 | 27 | 2687,24 |
| compact | 87,60 | 249,77 | 27 | 2804,49 |
| light | 103,52 | 265,69 | 30 | 2670,30 |

El selector eligió **compact** para la carga de CPU.

Cada configuración se ejecutó en procesos nuevos, con un único modelo por proceso. Se realizaron dos rondas en orden inverso con lotes distintos entre rondas. Para cada política se registraron dos pasos de memoria en cada proceso y ronda. Las medianas de tiempo usan tres pasos separados por ronda y el tiempo del proceso más lento. Permiten detectar costes de recálculo, pero seis observaciones por opción no establecen una ventaja de velocidad.

Las salidas y pérdidas se verifican en todos los pasos. Los pesos iniciales y las huellas de los pesos, gradientes y ambos momentos de AdamW se comparan por proceso en tres puntos. Se valida el inventario de operaciones FSDP del paso instrumentado y que se mantiene la secuencia de operaciones TP observada. Los bytes evitados son entradas lógicas de colectivas por participante.

### Cómo interpretar los dos registros de CPU

- `tracked/summary.json` contiene la medición principal. MemTracker de PyTorch sigue la vida de los almacenamientos de tensores visibles en el contexto. El pico adicional es el máximo menos el inicio del paso. No mide la RAM total del proceso, memoria de bibliotecas externas ni la VRAM.
- `cpu01/summary.json` conserva la primera medición exploratoria. Al sumar eventos de asignación y liberación del perfilador se obtuvieron saldos finales variables para el mismo conjunto de tensores vivos. El filtro rechazó ambas opciones y devolvió el control. Para comprobar si el pico se repetía se usó un segundo método de seguimiento de los tensores y se repitieron todas las opciones. Los dos métodos se presentan por separado. Los archivos de `diagnostico/` reproducen el primer método al sustituir los dos módulos homónimos en una copia del paquete.
- En GPU se usan directamente los contadores de CUDA de PyTorch. Los valores de CPU no se reutilizan para aprobar una política de GPU.

## Prueba en Kaggle

1. Activa dos GPU y ejecuta todas las celdas de `Planlock-E012-Kaggle.ipynb`.
2. El cuaderno usa procesos independientes, ocho pasos de calentamiento, una captura y doce pasos de medición por configuración y ronda. Se comprueba cada GPU por separado, con dos rondas en orden inverso. La segunda ronda cambia los datos.
3. En cada dispositivo y ronda se exige que no aumenten el máximo adicional por paso, el máximo absoluto de memoria asignada durante las mediciones ni el máximo asignado al arrancar. La memoria reservada por el asignador se registra aparte. La regla no limita la caché, el contexto CUDA o asignaciones ajenas a PyTorch.
4. Si las dos opciones cumplen, se prioriza el ahorro de comunicaciones. Si ambas exceden el control, se usa `base`. Un fallo de exactitud o una captura incompleta invalida el ensayo. La calibración prueba ambas opciones y por tanto puede superar el pico de referencia. El resultado es una selección empírica para esta carga, sin garantía para otras longitudes, modelos o dispositivos.
5. Se reconstruye la opción elegida y se compara una nueva actualización con el control. El ZIP de salida incluye `reaplicado.json` solo si esta prueba termina correctamente. En caso de error se conservan los registros disponibles.

## Uso local

La auditoría y las pruebas de archivos solo requieren Python 3.10 o posterior. El entrenamiento local se verificó con Python 3.12 y PyTorch 2.16.0+cpu con Gloo. Se utilizó un hilo OpenMP por proceso. Usar directorios nuevos.

```sh
python -m unittest -v test_memory
python audit_memory.py tracked
python audit_memory.py cpu01
python bench.py nuevo_cpu --cpu --legacy
python apply_selected.py nuevo_cpu
```

Para dos GPU CUDA con NCCL se ejecuta lo siguiente.

```sh
python bench.py nuevo_gpu
python apply_selected.py nuevo_gpu
```

La función `calibrated_build` de `apply_selected.py` reconstruye el modelo con la política verificada. La configuración, semilla, número de procesos, versión de PyTorch y dispositivo deben coincidir con la calibración. La opción de CPU reducida `--small` es solo para depuración. El código de la batería E0.11 original permanece intacto.

