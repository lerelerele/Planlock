# Planlock E0 · Distribuciones de TorchTitan y diagnóstico E6

El resultado más reciente es candidate03.json. El archivo map.json, el extractor inicial y los informes 01 y 02 se conservan para comparar con la clasificación anterior. El auditor nuevo transforma ese inventario antes de medir. Los campos diagnostic expresan [numerador, denominador, supera el límite]. e6_computed permanece en false porque solo se han contrastado rutas parciales.

## Reproducción sin GPU

Desde la carpeta Planlock con Python 3.12 y la biblioteca estándar se puede repetir la auditoría sin instalar TorchTitan.

```sh
python scripts/e0_native_audit.py .. --output ../revision-nueva.json
python scripts/e0_paths_audit.py ..
python scripts/audit_structural.py ..
python -m unittest discover -s tests
```

La primera orden requiere un destino externo que no exista. Para repetir las mediciones en una carpeta nueva se necesitan las dependencias de TorchTitan en el commit 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6 y PyTorch con Gloo. Se usó 2.16 CPU.

```sh
python scripts/e0_native.py ../../titan ../../nuevo/native
```

Copiar inventory.json y map.json al directorio nuevo antes de usarlo como raíz de la auditoría. Los informes de cada proceso se encuentran en native. Los informes de paths y verified-endpoints corresponden al contraste anterior.

## Resultados por proceso

Se aplicó la configuración de los modelos de depuración y se comprobó la presencia de 69 rutas configuradas en Llama y 107 en DeepSeek. Cada modelo aportó 25 módulos ejecutados individualmente con entradas sintéticas FP32. Se usó Module.parallelize de TorchTitan con una malla TP de dos procesos. Se ajustó el dispositivo de la malla a CPU y se suministró la partición de entrada. Las salidas y las colectivas del forward se observaron con el perfilador. Cada salida se comparó con la referencia local. Tolerancias relativa 2e-5 y absoluta 2e-6.

| Modelo | Módulos | Llamadas con SP | Llamadas sin SP | Mayor error absoluto |
|---|---:|---:|---:|---:|
| Llama | 25 | 19 | 12 | 4,18 × 10⁻⁷ o menos |
| DeepSeek | 25 | 19 | 7 | 2,39 × 10⁻⁷ o menos |

El control sin paralelismo de secuencia (SP) deja parciales las cinco salidas de expertos compartidos. Las comunicaciones posteriores para reconstruirlas y verificar los valores están fuera del recuento. Las cifras no miden el rendimiento de un paso completo.

## Corrección de la hipótesis

El inventario anterior usaba MoE y SharedExperts como roles. El vocabulario de §1.3 no incluye esos nombres de módulos. En deepseek_v3/model.py la normalización alimenta la rama MoE. En common/moe.py la entrada se entrega a los expertos compartidos y su salida se suma a la otra rama. En common/feed_forward.py las proyecciones w1 y w3 consumen la entrada y w2 genera la salida. La suma queda clasificada como Opaque. Este análisis de consumidores combina lectura del código y observación de los módulos aislados.

Con SP activo cada rama compartida reunió la entrada una vez y redujo la salida una vez, igual que la capa densa. Por tanto se propone agrupar Norm a ColLinear con multiplicidad L y RowLinear a Opaque con multiplicidad 2·L. El cálculo anterior de siete proyecciones en DeepSeek dejaba fuera las cinco de expertos compartidos, lo que da doce sitios en total. Las dos plantillas redundantes desaparecen. La fórmula 2·L+1 para las normalizaciones sigue pendiente de incorporación formal en §1.7.

| Criterio provisional | Denso | Expertos |
|---|---:|---:|
| E6a, transiciones desconocidas | 0/28 | 0/39 |
| E6b, ambos roles opacos | 0/28 | 0/39 |
| E6c, roles opacos | 2/56 | 2/78 |
| E6d, ejes opacos | 0/62 | 0/83 |

No se detectó Shard sobre eje opaco. Los recuentos se calculan por plantilla única sin ponderar por repeticiones.

## Alcance pendiente

Falta comprobar que los productores y consumidores reales coincidan en las ejecuciones integradas, con los grupos de contexto, etapas, expertos y distribución de parámetros de las referencias de 8 y 32 GPU. Los resúmenes físicos archivados no incluyen todas las rutas. En particular, el control TP con expertos compartidos no ejecutó la distribución entre expertos. Hay que finalizar la calibración, ratificar las multiplicidades, volver a generar los mapas completos y volver a evaluar E6 antes de cerrar E0. El protocolo público y la población ciega permanecen intactos.
