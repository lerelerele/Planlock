# Planlock E0.22 · Orden de entrega de bloques en GPT-OSS 120B

## Estado

El prototipo queda en la rama local de pruebas. **No se activa en el chat.** La comparación cruzada produjo un aumento del 18,04 % en el tiempo interno agregado de las cuatro preguntas. Solo mejoró dos de las cuatro preguntas y fue más rápido en 61 de los 121 pasos. La diferencia mediana por paso fue del 0,06 % a favor de la variante. Una sola pregunta explica casi toda la pérdida agregada. Si se retira esa pregunta en un análisis de sensibilidad, la variante tarda un 0,06 % más. El resultado principal incluye todas las observaciones.

En las consultas fijas sin trazas se midieron 86 pasos por método. El control tardó 43,35 s en la generación y la variante 46,44 s. Aunque la variante ganó tres preguntas por márgenes pequeños, perdió más tiempo en la suma en Python del que recuperó en las otras tres. El total de las peticiones pasó de 109,80 a 115,03 s. Se trata de una sola pareja de sesiones fijas.

La opción 4 de Iniciar-Planlock.cmd mantiene E0.20 y Chat-Planlock-E021.cmd conserva el experimento de residencia en RAM. La biblioteca de E0.22 está aislada en el directorio de datos de este ensayo.

## Hipótesis y alcance

En llama.cpp b13815 el lector usado en este equipo ya mantiene ocho trabajadores, 32 posiciones de 2 MiB de memoria fijada y lecturas directas con OVERLAPPED en Windows. Los trabajadores pueden terminar en cualquier orden. En el control, el hilo principal espera cada bloque en el orden de petición, copia los datos a la caché en RAM y solicita su transferencia a la GPU.

La variante entrega primero los bloques que ya están listos, permite que los trabajadores hagan las copias a RAM y envía los aciertos de RAM mientras los trabajadores procesan el resto de la capa. Sincroniza esos aciertos antes de consumir la cola de terminaciones. Se combina más de un cambio de implementación. El ensayo no identifica la contribución individual de cada uno.

Solo se usan expertos ya elegidos para la capa actual en pasos unitarios. Se conserva la política 7 de E0.21, con 811 posiciones de GPU y 974 de RAM. No se piden datos de capas futuras. Se comprueba que las escrituras en RAM y en cada tensor de destino sean disjuntas. Se reutiliza cada posición del anillo tras su evento o una sincronización del dispositivo. Si faltan destinos persistentes, las regiones se solapan o se exceden las 32 posiciones, se emplea el camino de control. Si falla una lectura se completa desde el archivo mapeado y se consumen las tareas pendientes. Un fallo de lectura invalida el ensayo.

## Diseño

El control de E0.22 utiliza el mismo binario que la variante. Cada sesión arranca un servidor local nuevo. La configuración de modelo, política, dispositivo, lote, semilla, contexto, margen de recursos y memoria procede de E0.21. En las dos sesiones cruzadas se exige coincidencia con la referencia de E0.21 en texto visible, longitudes, prefijo y contadores de fallos GPU, fallos RAM y copias duplicadas por paso. Se comprueba también que las dos sesiones leen el mismo número de bloques en cada paso. No se guardan las identidades de todos los expertos ni los tokens internos del modelo.

| Modo | PLANLOCK_IO | Contadores | Programación |
|---|---:|---|---|
| stock | 0 | Apagados | Control durante toda la sesión |
| stream | 1 | Apagados | Variante durante toda la sesión |
| abba | 2 | Activos | A, B, B, A por paso, repitiendo el ciclo |
| baab | 3 | Activos | B, A, A, B por paso, repitiendo el ciclo |

A es el control y B la variante. El ciclo comienza en la primera generación y continúa entre consultas. Las sesiones cruzadas empiezan con una lista de 23 pasos. Esta lista se informa aparte. Después se emparejan los 121 pasos de cuatro preguntas de chat. El tiempo interno va desde el punto de instrumentación de la primera capa hasta el de la última capa. El tiempo de servicio agrega el tramo de preparación y envío de cada capa. El tiempo de espera se limita a las esperas del hilo principal en las variables de condición. Incluye la espera de los trabajadores, que también copian en la variante. Estas medidas se solapan entre sí y no son contadores físicos del NVMe o de Vulkan. La posición de un bloque se considera cambiada cuando difiere de su ordinal original dentro del lote.

Las sesiones fijas usan otras cuatro preguntas. Primero se mide el control y después la variante. No hay trazas por paso. Se comparan el tiempo de generación del servidor y el tiempo total de las peticiones sin incluir el arranque. La velocidad divide la suma de tokens generados menos el primero de cada respuesta entre los segundos de generación. Incluye tokens internos. La duración del procesamiento de entrada puede variar aunque cambie únicamente el código que se ejecuta durante la generación.

Para habilitar el ensayo se exigen respuestas y volúmenes comparables en el cruce, entradas y salidas coincidentes en las sesiones fijas, al menos un 5 % de reducción de tiempo en ambas comparaciones, mejora en tres de cuatro preguntas en cada una y un aumento del tiempo total fijo de como máximo un 5 %. La sensibilidad al retirar cada pregunta se calcula solo como diagnóstico. No se descartan mediciones al decidir.

## Comprobar resultados con Python 3.12

Desde experiments/E022, usa la raíz del ZIP descomprimido como $D para verificar los datos incluidos. El directorio de salida de export22.py debe estar vacío. Los CSV usan punto y coma, coma decimal y UTF-8. Las pruebas de Python simulan los datos y no cargan el modelo.

~~~powershell
$D = (Resolve-Path '..\..\..\Planlock-datos').Path
python -m unittest test_e022
python audit22.py $D "$D/E022"
python timing22.py $D "$D/E022"
$T = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ('pl22-tables-' + [guid]::NewGuid().ToString('N')))
python export22.py $D "$D/E022" $T.FullName
~~~

## Reconstrucción local opcional

La compilación usa el ZIP verificado de llama.cpp 68ce80193 conservado con E0.21, los archivos de E0.19, Visual Studio 2019 Community, MSVC 14.29.30133, CMake y Ninja. Primero se reproduce la fuente modificada de E0.21 y se verifica su huella. Después se aplica el cambio de E0.22 en una carpeta nueva y se comprueban las exportaciones de la biblioteca.

~~~powershell
$B = Join-Path $env:TEMP ('pl22-build-' + [guid]::NewGuid().ToString('N'))
.\build22.ps1 -Archive "$D/E021/llama-src.zip" -Data $D -Output $B
.\test-reader.ps1 -Build $B
~~~

La prueba de C++ usa las funciones de planificación, espera, división y entrega de la fuente generada, cuya huella verifica. Sustituye el disco y el dispositivo por dobles de prueba y reduce cada posición a 256 bytes. Comprueba datos desalineados, último bloque corto, llegadas invertidas, aciertos, regiones solapadas, reutilización del anillo con y sin eventos, lotes grandes y un fallo de lectura. La GPU real se usa solo en las mediciones del modelo.

## Repetición con los pesos locales

Ejecuta estas órdenes desde experiments/E022 con los datos locales de E0.19 a E0.21 ya verificados y el perfil intermedio disponible. Para medir una recompilación, cambia $E por la carpeta engine recién generada antes de calcular la huella. Usa solo bibliotecas de procedencia comprobada. Una recompilación puede producir un binario con otra huella.

~~~powershell
$E = "$D/E022/engine"
$R = Join-Path $env:TEMP ('pl22-run-' + [guid]::NewGuid().ToString('N'))
$H = (Get-FileHash "$E/llama.dll").Hash.ToLowerInvariant()
foreach ($G in @('cross','fixed')) {
    python run22.py $D $R $E $G --library $H
    if ($LASTEXITCODE -ne 0) { throw "No se completó el grupo $G" }
}
python audit22.py $D $R --save --library $H
python timing22.py $D $R --library $H
~~~
