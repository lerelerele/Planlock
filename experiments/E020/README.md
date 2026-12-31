# Planlock E0.20 · Menos lecturas en consultas independientes de GPT-OSS 120B

## Uso en este equipo

Abre **Iniciar-Planlock.cmd** en la carpeta E019. El menú ofrece tres opciones para el modelo de 120B.

| Opción | Objetivo | Comportamiento |
|---|---|---|
| 4 | Reducir la espera entre preguntas | Si la comprobación de E0.20 es favorable y hay recursos, usa el perfil intermedio y conserva el cálculo del prefijo común mientras siga abierta la sesión. |
| M | Dejar más RAM libre | Prioriza el perfil ligero de E0.19, con cachés de expertos de 9 GiB en GPU y 6 GiB en RAM. |
| A | Volver al comportamiento anterior | Ejecuta el selector de E0.19 sin reutilizar el cálculo del prefijo. |

Las opciones se aplican solo a la sesión actual. Para cambiar, deja la pregunta en blanco, pulsa Intro y abre de nuevo el menú. El motor y los pesos de E0.19 se conservan. Se mantienen los límites de 2.048 tokens de contexto y 256 tokens de salida. El lanzador revisa el modelo, la compilación, el controlador, la ocupación, la temperatura y la memoria disponible. Si no puede validar E0.20, recurre a E0.19. Si el perfil intermedio no tiene margen, intenta otro perfil validado sin activar la reutilización. Si cambias de motor o equipo, vuelve a medir E0.19 antes de calibrar E0.20.

Cada pregunta se envía de forma independiente. La opción 4 permite que llama.cpp conserve en memoria temporal el estado de la petición anterior y reaproveche los tokens idénticos desde el inicio. La petición no incluye el historial de mensajes. La primera consulta parte de cero. Para vaciar ese estado entre preguntas, cierra la sesión o utiliza A. La ejecución normal no registra las rutas de expertos. La opción de reutilización puede cambiar el cálculo numérico y no garantiza que todas las respuestas sean idénticas.

## Qué se comprueba

El perfil del ensayo es el intermedio de E0.19, con 10 GiB de caché de expertos en GPU y 12 GiB en RAM. Se conservan el servidor Vulkan de llama.cpp b13815, el mismo archivo MXFP4, un único usuario local, ocho hilos, temperatura cero, semilla 19019 y el mismo presupuesto de contexto y salida. Las dos modalidades usan lectura directa y el mismo límite de caché de peticiones en RAM. La comparación cambia el parámetro cache_prompt de la API de chat. Cada petición contiene un único mensaje de usuario.

1. En la calibración se inicia un servidor nuevo para cada modalidad. Se ejecutan las cuatro preguntas de cal en el orden base y luego reutilización. Las trazas MCT1 se limitan a esos ejemplos públicos. Se deja dormir un momento el servidor para cerrar la traza antes de terminar el proceso.
2. En la comprobación se usan las cuatro preguntas diferentes de check en el orden inverso. Se desactiva el registro de rutas, que puede cambiar la ejecución del motor.
3. En cada pareja de sesiones se verifica la salida visible de las cuatro preguntas por su huella, la respuesta esperada, el estado de cierre, los tokens, el hardware y los márgenes de recursos. La primera pregunta se guarda por separado. Para las tres restantes se calcula la reducción porcentual de cada pareja y después la mediana de esas tres reducciones.
4. Se requiere que en ambos grupos coincidan todas las salidas visibles y que las tres preguntas posteriores a la primera reutilicen tokens. Se exige al menos un 5 % de reducción mediana tanto en las lecturas del proceso como en el tiempo hasta el primer texto visible, con al menos dos victorias de tres por métrica y grupo. La duración completa no puede empeorar más de un 5 % de mediana por grupo. Si no se alcanza el criterio se conserva E0.19.

Las lecturas de Windows incluyen todas las operaciones de entrada del proceso entre el envío y el final de una petición. La lectura directa de expertos que informa llama.cpp se mide aparte durante la calibración e incluye el calentamiento. Las diferencias de tiempos entre sesiones pueden depender de otros procesos. Esta muestra pequeña no representa conversaciones largas, documentos, razonamiento complejo ni herramientas.

## Predicción de expertos

El lector valida la cabecera MCT1, las dimensiones y la integridad de los bloques registrados. Separa las evaluaciones unitarias de decodificación de los lotes de entrada. Solo acepta el número de pasos que corresponde a los tokens generados menos el primero de cada respuesta. Los lotes grandes pueden eludir el registro. Las trazas no contienen el texto, pero su contenido depende de las consultas. Úsalas únicamente con ejemplos públicos.

La simulación aprende frecuencias por capa y asociaciones entre dos capas sucesivas con las dos primeras preguntas. Congela los contadores antes de las dos últimas. Tras observar una capa del token actual, pronostica como máximo un experto para la siguiente, excluyendo los que estima residentes. Se simula una caché LRU única de 1.785 posiciones para la decodificación. La política real de llama.cpp tiene dos niveles y considera frecuencia, antigüedad y lotes de entrada. El cálculo simulado de fallos no mide las lecturas físicas ni la latencia. Una propuesta fallida añade el tamaño de las tres matrices del experto al coste estimado. El lanzador no realiza lecturas especulativas.

## Reproducción en PowerShell

Desde la carpeta E020, usa el mismo intérprete de Python 3.12 que el lanzador o uno equivalente. No hacen falta paquetes externos. Para comprobar los resultados con los datos ya instalados, sin levantar el servidor, ejecuta lo siguiente.

```powershell
$D = (Resolve-Path '..\..\..\Planlock-datos').Path
python -m unittest test_e020
python certify20.py "$D\E019\120b\selection.json" "$D\E020" --trace
```

Para recalibrar se necesita el modelo verificado y los perfiles válidos de E0.19. Usa una carpeta nueva en la unidad local. Ejecuta las órdenes en serie. Se omiten los registros completos del servidor en la copia de resultados. El análisis solo necesita los dos resúmenes de lectura directa y las trazas.

```powershell
$R = Join-Path $env:TEMP ('planlock-e020-' + [guid]::NewGuid().ToString('N'))
python run20.py "$D\E019" $R cal
python run20.py "$D\E019" $R check
python certify20.py "$D\E019\120b\selection.json" $R --save --trace
python asistente20.py "$D\E019" --modo chat --resultados $R
```

Para volver al conjunto anterior omite el parámetro de resultados. El modo anterior también está disponible con --modo anterior. Los pesos, el historial de Git y los ejecutables se conservan fuera del paquete de medidas. Consulta la [API de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/68ce80193/tools/server/README.md) y el [código de la caché de expertos](https://github.com/ggml-org/llama.cpp/blob/68ce80193/src/llama-moe-cache.cpp) para revisar las funciones del motor.
