# Planlock E0.21 · Residencia de expertos en GPT-OSS 120B

## Abrir el chat experimental

Ejecuta **Chat-Planlock-E021.cmd** si quieres probar la política de RAM con consultas independientes. La validación general sigue exigiendo que mejoren las listas y el chat. Este lanzador separado permite ensayar solo el chat si este supera su criterio y se mantiene la equivalencia de respuestas en las otras pruebas. Es una opción exploratoria elegida tras ver la diferencia entre tareas. No modifica la selección automática. Para el uso habitual abre Iniciar-Planlock.cmd en la carpeta E019 y elige 4.

Se verifican los resultados instalados y la biblioteca antes de arrancar. La ejecución interactiva desactiva los contadores por paso y las trazas de rutas. El contexto es de 2.048 tokens y la salida máxima de 256 tokens, incluidos los internos. Una pregunta vacía cierra la sesión. Si el perfil intermedio no tiene margen, la sesión experimental se detiene.

## Qué cambia

Este ensayo prueba una política de sustitución de la caché en RAM. La GPU conserva su algoritmo. En las evaluaciones unitarias se busca espacio en la RAM entre los expertos que ya están en la GPU, sobre todo aquellos que se han utilizado con frecuencia y hace poco. Las consultas de chat siguen usando la reutilización del prefijo de E0.20. No se modifica la selección de los cuatro expertos por capa ni los pesos MXFP4. El lanzador de uso diario se conserva en E0.20.

El programa usa una copia aislada de llama.cpp b13815 con una biblioteca **llama.dll** compilada en el equipo. Se verifican el servidor, los componentes auxiliares, la biblioteca, la compilación, el archivo de pesos, el controlador y el perfil intermedio de E0.19. Ambas modalidades se ejecutan con la misma biblioteca y contadores. El modo base conserva el criterio de expulsión del código original. El modo plan activa la variante 7. El ejecutable del servidor identifica la compilación original aunque la biblioteca se haya recompilado con MSVC. Por eso se registra también la huella de la biblioteca.

La prueba necesita 811 posiciones de caché en GPU y 974 en RAM, con 36 capas y 128 expertos por capa. El programa comprueba los márgenes de E0.19 antes de cargar y durante las consultas. Los procesos se inician en serie, en bucle local, con una clave temporal, en modo offline y sin la interfaz web del servidor.

## Cómo se eligió el criterio

El programa de simulación usa la clase de caché del motor en C++ y las dos trazas de E0.20. Empieza con dos niveles vacíos y reproduce 86 pasos unitarios por traza sin cargar pesos. No reproduce el calentamiento, la entrada por lotes, las transferencias ni las esperas del NVMe. Los aciertos en RAM dependen de los fallos de la GPU. El simulador mantiene las dos cachés y permite solapamiento entre ellas.

Se comparan el control y siete criterios en policy21.h. La variante 7 obtuvo el menor número de fallos de RAM en las dos trazas simuladas. Elige la puntuación máxima entre las posiciones válidas que la capa actual no necesita. Cuando hay huecos se mantiene la asignación del motor. El primer término es (edad + 1) / (frecuencia + 1). Si el experto ya está en la GPU se añade 16 × frecuencia / (edad + 1). La edad y la frecuencia con decaimiento provienen de los contadores de uso de la GPU. Esta es una heurística experimental, sin conocimiento de las rutas futuras.

La segunda ejecución del simulador cronometra solo el procesamiento de los eventos en memoria con doce parejas alternadas por traza, después de una vuelta de calentamiento. Permite estimar el coste adicional del algoritmo en la CPU, sin medir la generación real.

## Prueba real

Se hacen 28 peticiones en seis procesos independientes. La calibración usa primero base y después plan con cuatro listas numéricas y una pregunta de aritmética. La comprobación invierte el orden y utiliza una lista inicial y cuatro preguntas distintas en español. La repetición vuelve a ejecutar las cuatro listas en orden de modalidades inverso al de calibración. Las primeras preguntas de chat se envían sin añadir historial. El control de prefijo de E0.20 sigue activo para todas las entradas de chat. Las listas utilizan la ruta de continuación de E0.19 sin reutilización.

Los resultados principales comparan las cuatro listas de calibración y las cuatro preguntas de comprobación, cada conjunto por separado. La lista inicial del segundo grupo y la pregunta aritmética del primero se conservan en el total y los datos. La primera lista de la calibración forma parte del grupo principal. Las sesiones de cada pareja deben producir el mismo texto visible, con los mismos tokens de entrada, reutilización, longitud de salida y número de fallos de GPU paso a paso. No se infiere identidad de los cálculos internos a partir de esos contadores.

El criterio exige una reducción del 5 % en el número de expertos leídos y en el tiempo total de generación para cada grupo principal, con mejora en al menos tres de las cuatro consultas por métrica. La duración completa del grupo no puede aumentar más del 5 %. La repetición se informa por separado. El resultado nunca instala una biblioteca encima de la original.

- Un paso completo corresponde a 36 capas con cuatro selecciones cada una. La primera predicción sale al procesar la entrada. Para N tokens generados se cuentan N − 1 pasos y se divide esa cifra por los segundos de generación informados por el motor. En el chat se incluyen los tokens internos.
- En cada paso se registra el número de fallos en GPU, los fallos en RAM que requieren leer los pesos y las posiciones duplicadas al finalizar las 36 capas. Cada experto que falta requiere 13.219.200 bytes de las tres matrices. El motor debe confirmar ese volumen y el modo de lectura directa sin fallos.
- El volumen de expertos durante la generación se informa por separado de las lecturas del proceso Windows. Estas últimas incluyen la entrada y otras lecturas. Ninguno de los dos constituye una medida física del NVMe.
- Al restaurar el contexto puede aparecer un paso parcial. Los contadores descartan el bloque si entra un lote o una secuencia no consecutiva de capas. La auditoría exige exactamente N − 1 muestras, sin recortar los registros.
- Los intervalos entre capas finales de pasos consecutivos se guardan por separado y omiten el primero de cada petición. La comparación de intervalos con iguales recuentos de fallos en dos pasos consecutivos es descriptiva. No controla todas las diferencias del sistema ni identifica los mismos expertos.

## Verificación sin GPU

Desde la carpeta E021 en PowerShell, usa Python 3.12 y los datos locales o la carpeta descomprimida del ZIP de resultados. La verificación no necesita el archivo del modelo.

~~~powershell
$D = (Resolve-Path '..\..\..\Planlock-datos').Path
python -m unittest test_e021
python audit21.py "$D/E019/120b/selection.json" "$D/E021" --repeat
python timing21.py "$D/E021"
~~~

Los CSV se pueden regenerar con export21.py indicando la referencia de E0.19, los datos de E0.21 y una carpeta de salida vacía. Se usan punto y coma, coma decimal y UTF-8.

## Reproducción en el equipo de prueba

Para repetir con la biblioteca ya verificada, ejecuta las tres series en orden, sin otro proceso que ocupe la GPU. Los archivos de medida y los registros completos se crean en una carpeta nueva. Los datos distribuidos omiten los registros completos.

~~~powershell
$D = (Resolve-Path '..\..\..\Planlock-datos').Path
$E = "$D/E021/engine"
$R = Join-Path $env:TEMP ('pl21-' + [guid]::NewGuid().ToString('N'))
$H = (Get-FileHash "$E/llama.dll").Hash.ToLowerInvariant()
foreach ($G in @('cal','check','repeat')) {
    python run21.py "$D/E019" $R $E $G --wait 180 --library $H
    if ($LASTEXITCODE -ne 0) { throw "No se completó el grupo $G" }
}
python audit21.py "$D/E019/120b/selection.json" $R --save --repeat --library $H
python timing21.py $R --logs $R
~~~

Para reconstruir la biblioteca en otra carpeta, build21.ps1 utiliza Visual Studio 2019 Community, MSVC 14.29.30133, CMake, Ninja, los componentes ggml del motor de E0.19 y las trazas de E0.20. Descarga el [ZIP del código fuente de llama.cpp 68ce80193](https://codeload.github.com/ggml-org/llama.cpp/zip/68ce80193). La preparación comprueba el SHA-256 del archivo, la revisión del ZIP y el código específico de la caché. El script conserva la licencia MIT junto a la biblioteca. Usa una carpeta nueva para cada compilación.

~~~powershell
$B = Join-Path $env:TEMP ('pl21-build-' + [guid]::NewGuid().ToString('N'))
.\build21.ps1 -Archive "$D/E021/llama-src.zip" -Data $D -Output $B
~~~

Una compilación nueva puede producir otra huella. Para probarla, dirige la variable $E a la carpeta engine de la compilación y calcula su huella antes de repetir las series. La verificación del conjunto original usa la huella fijada en el código. Los únicos modos de la biblioteca del ensayo son el control y la variante 7. El resto de los criterios solo se usan en la simulación.
