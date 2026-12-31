# Planlock · Plan de desarrollo tras E0.12
29 de diciembre de 2026 · Actualización de la revisión v11 · Propuesta de trabajo

## 1. Qué debe elegir Planlock

Recomendar una configuración comprobada para un modelo, un equipo y una prioridad del usuario. Mostrar qué gana, qué cuesta y cuándo conviene mantener la configuración actual.

**Primera entrega propuesta**

Un selector para entrenar en dos GPU con PyTorch. El usuario fija un límite de memoria y elige entre reducir el tiempo por paso, reducir la memoria o reducir la comunicación. Si ninguna opción cabe, se avisa al usuario antes de ejecutar.

### Qué pasó en las dos Tesla T4

| Configuración | Paso, ms | Pico extra, MiB | Pico total¹, MiB | Reserva, MiB | FSDP² |
| --- | --- | --- | --- | --- | --- |
| Control | 194,53 | 96,47 | 276,15 | 406 | 32 |
| Ligera | 192,40 | 96,47 | 276,15 | 416 | 30 |
| Compacta | 226,11 | 87,09 | 266,90 | 418 | 27 |

¹ Máximo asignado por PyTorch en los pasos medidos. La reserva se mide aparte. ² Llamadas FSDP por proceso en el paso instrumentado. E0.12 usó un modelo sintético de 28.342.016 parámetros, dos rondas y 24 pasos medidos por opción.

La compacta evitó cinco llamadas y redujo un 9,72 % el pico adicional y un 3,35 % el pico total asignado. A cambio, tardó un 16,24 % más y reservó 12 MiB más. La ligera igualó el pico asignado del control. Su ventaja de tiempo del 1,09 % cambió de signo entre rondas.

**Decisión para E0.12**

Con los umbrales propuestos en la página siguiente, ninguna variante desplaza al control como opción general. La compacta sigue siendo una candidata si permite ejecutar una carga que antes no cabía.

### Cómo cambia la decisión

- [ ] **Memoria · Probar la compacta cuando el límite sea la memoria asignada**  
  Medir además cuánto lote o contexto admite el equipo. Si el límite afecta a la reserva, comprobarla expresamente. No se ha demostrado que quepa un modelo mayor.

- [ ] **Velocidad · Mantener el control como opción predeterminada**  
  En v11 una regla manual ganó las 48 comparaciones de tiempo frente al selector. La siguiente prueba debe separar el valor de elegir capas del efecto de recalcular activaciones.

- [ ] **Producto · Conservar el detector y abrir una línea de optimización separada**  
  El detector busca cambios costosos en el código. El selector busca una configuración útil para el equipo. Cada línea necesita su propia prueba de éxito.

Fuentes internas · Planlock-Revision-v11.pdf y Planlock-E012-_xk0s3k6.zip. Se recalculó el resumen desde los registros de los dos procesos y se comprobó la reaplicación de la variante seleccionada.

## 2. La próxima prueba en Kaggle

E0.13 debe responder cuánto aporta el orden de las capas y cuánto aporta el recálculo. E0.14 decidirá si compensa automatizar la elección.

### E0.13  /  Comparaciones con la misma carga

| Prueba | Retener¹ | Recalcular¹ | Qué permite averiguar |
| --- | --- | --- | --- |
| Control | Nada | Nada | Coste sin intervención. |
| Manual inicial | 1 a 5 | Nada | Referencia sencilla de E0.11. |
| Manual final | 5 a 9 | Nada | Efecto de mover la retención al final. |
| Solo recálculo | Nada | 0 a 6 | Ahorro atribuible al recálculo. |
| Compacta | 5 a 9 | 0 a 6 | Efecto de combinar ambas técnicas. |
| Ligera | 8 y 9 | Nada | Coste de retener solo dos bloques. |

¹ Bloques numerados desde cero. Misma carga E0.12 en FP32, dos T4, datos, pesos iniciales, AdamW y presupuesto de retención comunes. Incluir la solución de PyTorch con la misma configuración para medir el coste propio del selector.

- [ ] **Explorar · Buscar el menor recálculo que cumpla el presupuesto**  
  Probar primero los seis controles. Con las opciones viables, variar cuántos bloques se recalculan y ensayar capas de diferente tamaño. Eliminar las opciones peores en tiempo y memoria para el mismo trabajo.

- [ ] **Validar · Separar el ajuste de la confirmación**  
  Congelar la política y el mejor control manual antes de cambiar semillas y sesión. Usar procesos limpios, una configuración residente y orden aleatorio equilibrado. Registrar los fallos de memoria, incluidos los de calibración.

- [ ] **Confirmar · Comparar 100 pares de pasos por decisión final**  
  Propuesta de cinco sesiones con dos bloques de diez pares por sesión. Invertir el orden de los bloques. Mostrar los resultados por sesión y la incertidumbre entre sesiones. Los pasos de una sesión no son ensayos independientes.

### E0.14  /  Regla propuesta para recomendar

Descartar cualquier discrepancia numérica o exceso del límite en una GPU. Para velocidad, buscar al menos un 5 % menos de tiempo frente al mejor control viable y confirmar la dirección en cuatro de cinco sesiones. Si hay dudas, mantener el control si es viable.

Para memoria, pedir que entre una carga útil antes inviable o que baje al menos un 5 % el pico total asignado con el mismo trabajo. Mostrar el coste en tiempo y la reserva. Son umbrales de producto propuestos, independientes del protocolo v14.

## 3. Del entrenamiento a la inferencia local

El objetivo para el PC es averiguar qué modelo puede ejecutar bien y si añadir una segunda GPU mejora la capacidad o la experiencia de uso. La inferencia tendrá mediciones propias.

### Escalar solo cuando la comparación lo justifique

- [ ] **E0.15 · Repetir la política nueva en modelos de distinto tamaño**  
  Empezar por 100 millones de parámetros y escalar a 500 y 1.000 millones si el equipo lo permite. Variar secuencia y lote por separado. Comparar con el mejor control manual y medir cuánto tarda en amortizarse la calibración.

- [ ] **E0.16 · Validar un entrenamiento real**  
  Usar pesos preentrenados, un conjunto de datos reproducible y un ajuste breve. Medir pérdida de validación, estabilidad, tiempo total y máximo de memoria. Publicar el alcance solo para las configuraciones que superen la prueba.

### Adelantar la referencia con una sola tarjeta

- [ ] **E0.17 · Empezar en la RTX 5080 disponible**  
  Esta medición puede avanzar en paralelo a E0.13. Seleccionar un modelo abierto, fijar motor, cuantización y entradas. Medir tiempo hasta el primer token, tokens por segundo, latencia p95, contexto máximo estable y VRAM. Separar carga inicial y generación.

- [ ] **E0.18 · Comparar la RTX 5080 sola con la RTX 5080 y la RTX 3080**  
  Cuando la 3080 esté disponible, medir enlace PCIe y transferencias reales. Comparar reparto manual, reparto automático del motor y propuesta de Planlock. Conservar la opción de excluir la tarjeta lenta.

- [ ] **E0.19 · Incorporar RAM y CPU para aumentar capacidad**  
  Comparar descarga parcial de capas a RAM con una y dos GPU. Probar NVMe solo si la RAM limita la carga. Evaluar la GTX 1070 únicamente si el motor y los controladores la admiten. No sumar la VRAM como si fuera memoria compartida.

- [ ] **E0.20 · Entregar un asistente local reproducible**  
  Detectar el hardware, preguntar por el objetivo, probar opciones seguras y explicar la recomendación. Guardar la configuración anterior, permitir revertir y recalibrar cuando cambien el modelo, el equipo o el software.

**Cuándo merece la pena usar otra GPU**

Debe permitir una carga antes inviable con latencia aceptable o mejorar el objetivo elegido para el mismo modelo y calidad. Hasta medir la referencia, la instalación de otra tarjeta no es requisito para avanzar.

## 4. Cómo proteger el estudio original

E0 sigue abierto. Las pruebas de rendimiento comprueban decisiones concretas de entrenamiento. La estabilidad de la huella de comunicación ante cambios reales de código sigue pendiente.

### Secuencia de validación del detector

- [ ] **A1 · Completar las huellas de referencia de TorchTitan**  
  Usar la revisión 9a711521ac29 para el modelo denso y el de expertos. Resolver los grupos sin identificar, los parámetros compartidos, las multiplicidades y las diferencias con la topología nativa. Contrastar los siete campos de cada plantilla.

- [ ] **A2 · Calcular E6 por separado para cada configuración**  
  Aplicar las reglas de v14 sin ponderar por repeticiones. Exigir cero transiciones desconocidas, como máximo un 10 % de plantillas con ambos roles opacos, un 25 % de roles opacos y un 10 % de ejes opacos. Ninguna partición puede usar un eje opaco.

- [ ] **A3 · Cerrar E0 antes de abrir la muestra ciega**  
  Identificar a los responsables de etiquetar y extraer las huellas de forma separada. Congelar el manifiesto, la especificación y los hashes. Firmar antes de examinar los 137 cambios candidatos. Mantener los criterios de abandono originales.

- [ ] **A4 · Medir falsas alarmas y cobertura**  
  Exigir cero falsos positivos por inestabilidad intrínseca en 20 refactorizaciones difíciles. El objetivo secundario es detectar al menos 8 de 10 cambios. Comprobar la cobertura confirmada del 40 % en los primeros 30 casos según el protocolo.

- [ ] **A5 · Empezar con informes opcionales**  
  Si el estudio supera las condiciones previstas, operar en observación. Antes de bloquear integraciones se requieren al menos un trimestre y 409 cambios consecutivos cualificados sin falsas alarmas con el detector congelado.

### Qué hacer si no se demuestra una ventaja

Si una regla manual iguala al selector, ofrecer la comparación y el informe de memoria sin prometer aceleración. Si una condición de abandono se activa, detener el estudio original según v14. Los resultados del optimizador experimental no compensan ese fallo.

**Entregables inmediatos**

Primero, una matriz de E0.13 con controles manuales y recálculo aislado. En paralelo, un inventario de lagunas de E0 y una referencia de inferencia con una sola GPU. Mantener separados los datos de las tres pruebas.

Referencias · Protocolo de huella estructural v14, registro de reproducibilidad, documentación E0.10 y auditoría E0.12. Este plan no modifica el protocolo ni autoriza publicar resultados o bloquear integraciones.
