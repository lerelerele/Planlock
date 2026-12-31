# Planlock · Calibración estructural 01

Desde la carpeta Planlock con Python 3.12 se pueden ejecutar las pruebas y la auditoría sin GPU.

```sh
python -m unittest discover -s tests
python scripts/audit_structural.py ..
python scripts/planlock_structural.py ../pairs/n2/0/retain.json ../pairs/n2/0/reshard.json
```

El tercer comando devuelve 1 al detectar la regresión prevista. Los demás estados son 0 para coincidencia, 2 para revisión y 3 para datos inválidos. Sin PyTorch se omiten las pruebas que necesitan sus modelos. Los cuadernos históricos mantienen sus algoritmos para reproducir las mediciones previas.

## Dos comprobaciones distintas

El módulo planlock_structural ofrece check y select para inventarios FSDP de esquema 5. Compara los eventos, los parámetros y la política por posición en el orden de registro. Acepta renombrados con orden y contenido estables. Conserva la revisión si se mueven nombres existentes o cambia el papel de la raíz. El desempate del selector usa orden de registro. Esto presupone modelos secuenciales y un uso de cada unidad. No garantiza equivalencia del código, del orden temporal o de la velocidad. Los inventarios indistinguibles no permiten identificar intercambios de unidades iguales.

El módulo e0_map agrupa las seis familias de candidatos de TorchTitan por sus siete campos. Mantiene la procedencia de cada término. La huella ignora el orden de entrada y conserva la multiplicidad de ejes repetidos. Los recuentos se restringen a esta revisión y este manifiesto. El resumen de HSDP comprueba solo la mecánica en cuatro procesos CPU. Las pruebas sobre pares de v5 y v6 no validan por sí solas el mapa de TorchTitan.

Para regenerar los candidatos se necesita TorchTitan en 9a711521ac2973fe230a3f38efc6aedfc7d1f9c6. Usar destinos nuevos fuera de Planlock.

```sh
python scripts/e0_reference_extractor.py --reference-repo ../../titan --hsdp-trace ../hsdp.json --output ../fresh.json
python scripts/e0_map.py ../fresh.json ../fresh-map.json
```

## Decisiones pendientes

En map.json hay 28 plantillas densas y 41 con expertos. Las seis agrupaciones marcadas con review requieren validación. La normalización final y las dos normalizaciones de cada bloque sugieren 2*L+1. En DeepSeek, la rama densa del bloque excluye la rama MoE, de donde se propone L_dense = L-L_moe. Las salidas de la atención y de la rama densa parecen compartir plantilla RowLinear hacia Opaque. Antes de aceptar 2*L-L_moe hay que comprobar por separado el consumidor y la distribución de ambas rutas. Estas expresiones compuestas no forman parte del §1.7 vigente.

Faltan la conciliación completa de las rutas reales, la calibración de identidades y pesos compartidos, y los cuatro controles E6 definitivos por configuración. Conservar E0 abierto. No usar estos resultados para bloquear integraciones. Antes del estudio ciego hay que cerrar la definición de los dos revisores, aclarar el caso de menos de diez positivos y firmar el protocolo final. No se incluyen cambios de la población reservada.
