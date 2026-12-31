# Planlock E0 · Contraste de rutas 02

La carpeta Planlock contiene el código. Desde ella se pueden contrastar los resultados archivados con Python 3.12 sin GPU.

```sh
python scripts/e0_paths_audit.py ..
python scripts/audit_structural.py ..
python -m unittest discover -s tests
```

Para regenerar las dos pruebas en carpetas nuevas se necesita el entorno de TorchTitan 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6 con sus dependencias, PyTorch 2.16 CPU y Gloo. El segundo argumento designa un directorio externo nuevo. El auditor espera paths y verified-endpoints junto al mapa y al inventario.

```sh
python scripts/e0_paths_cpu.py ../../titan ../../nuevo/paths
python scripts/e0_endpoints_cpu.py ../../titan ../../nuevo/verified-endpoints
```

## Qué se comprobó

Ambos procesos ejecutaron por separado los modelos de depuración de seis capas con pesos FP32, atención SDPA y 16 tokens, incluida la retropropagación. Se observó el primer consumidor de las salidas y la existencia de gradientes finitos en las normalizaciones. En cada modelo hay 13 pesos distintos asociados a normalizaciones de ancho D. En DeepSeek se registraron aparte seis normalizaciones de ancho Rkv. Esto respalda la multiplicidad candidata 2·L+1 de cinco agrupaciones. Los 13 sitios lógicos no implican 13 llamadas físicas.

Para la sexta agrupación, las seis salidas de atención de DeepSeek y la salida de su única capa densa desembocan en sumas residuales. Se reprodujeron las siete proyecciones capturadas por separado con DTensor y dos procesos Gloo. Se impuso la partición de entrada y se solicitó la de secuencia. El perfilador registró un ReduceScatter por proyección y proceso. La comparación con la salida completa dio un máximo absoluto de 8,94 × 10⁻⁸. Esto respalda 2·L−L_moe para esta configuración. Queda por comprobar que la ejecución nativa elija esas mismas distribuciones.

## Entrada y salida

El ensayo aisló los módulos originales de entrada y salida y los reunió en una sola unidad FSDP, sin paralelismo de etapas. En ambos modelos hubo dos AllGather y un ReduceScatter por proceso, tanto con pesos compartidos como con pesos independientes. Compartir el parámetro redujo de 1.048.576 a 524.288 el número de elementos únicos del par. La función endpoint_identity se ejecuta antes de envolver el modelo. Si detecta almacenamiento compartido con objetos distintos, solicita revisión. Los recuentos físicos por sí solos no determinan si una transición lógica sirve a dos roles. En tal caso el borrador exige HUELLA_NO_DERIVABLE. La configuración nativa de TorchTitan excluye compartir estos pesos con paralelismo de etapas.

## Estado

El mapa y el protocolo originales permanecen intactos. Las dos fórmulas compuestas son propuestas de calibración. Faltan la correspondencia con los grupos y las distribuciones nativas de las configuraciones completas, las demás rutas y la validación final de E6. E0 permanece abierto. No se consultaron PR de la muestra ciega.
