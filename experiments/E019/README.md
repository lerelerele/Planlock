# Planlock E0.19 · Inferencia en Windows con una RTX 5080, RAM y NVMe

Este piloto ejecuta Qwen2.5 Coder 32B Q4_K_M, una copia de GPT-OSS 20B MXFP4 y GPT-OSS 120B MXFP4 con llama.cpp b13815 para Windows x64 y Vulkan. El selector usa las mediciones de este equipo. Es una rama de inferencia independiente del estudio de entrenamiento distribuido.

## Inicio local

Abre **Iniciar-Planlock.cmd**. La opción 1 abre Qwen con la configuración validada. La 2 usa GPT-OSS 20B y prioriza colocar todos los expertos en la GPU si hay margen. La 3 fuerza la caché de GPU, RAM y lectura del disco. La 4 abre GPT-OSS 120B con la política de chat de [E0.20](../E020/README.md) si se ha validado. La tecla M prioriza dejar RAM disponible. La tecla A conserva el selector original de E0.19, que busca el menor tiempo mediano en las listas de prueba dentro del margen de memoria libre. La 5 sale del menú. Si falla la comprobación de memoria o cambian los pesos, el controlador o el motor, revisa el aviso antes de repetir. No se cierran programas ajenos.

Cada pregunta es independiente. El contexto es de 2.048 tokens y la salida está limitada a 256 tokens. Pulsa Intro con la línea vacía para salir y liberar el modelo. El servidor temporal escucha en la dirección local de bucle invertido con una clave aleatoria de sesión y sin interfaz web. El lanzador borra su registro temporal al salir normalmente. El motor queda instalado en la carpeta de datos y no requiere que esté abierta la aplicación Ollama.

Desde la carpeta del código, con Python 3.12 y la variable D apuntando a la carpeta de datos, también se puede ejecutar en PowerShell.

```powershell
$D = (Resolve-Path '..\..\..\Planlock-datos\E019').Path
python lanzar.py $D --pregunta "En Python, ¿cuánto vale sum(range(1,11))?"
python lanzar.py $D --modelo gpt20
python lanzar.py $D --modelo gpt20 --memoria
python lanzar.py $D --modelo gpt120
```

## GPT-OSS 120B en la RTX 5080

La variante [GGUF MXFP4 de ggml-org](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF/blob/f59990363fbbb67f01bce03e5e7bf0929e3e320b/gpt-oss-120b-MXFP4.gguf) ocupa 63.387.346.208 bytes. Se guarda una única copia completa en el NVMe, fuera de Git. llama.cpp mapea el archivo, mantiene los tensores de uso común y reserva dos cachés de expertos. Cuando falta un experto en ambas cachés, lo lee del archivo. Los contenidos de las cachés cambian al generar cada respuesta.

El selector comprueba tres muestras de memoria, temperatura y ocupación. Una vez iniciado el motor, el monitor examina aproximadamente cada segundo los recursos del sistema y la GPU. Si detecta presión grave o tres muestras seguidas fuera de margen, solo detiene el proceso que acaba de iniciar. El usuario puede seguir utilizando su ordenador. Las pruebas pueden perder comparabilidad si cambia la actividad de otras aplicaciones.

| Perfil | Caché solicitada en GPU | Caché solicitada en RAM | VRAM libre inicial | RAM libre inicial |
|---|---:|---:|---:|---:|
| Equilibrado | 11 GiB | 12 GiB | 14,5 GiB | 19 GiB |
| Intermedio | 10 GiB | 12 GiB | 13,5 GiB | 19 GiB |
| Automático en GPU | Según llama.cpp | 8 GiB | 14 GiB | 18 GiB |
| Ligero | 9 GiB | 6 GiB | 12,5 GiB | 13 GiB |

El lanzador cruza el consumo observado con los recursos libres al arrancar. Exige una previsión de al menos 3 GiB de RAM libre, 3 GiB de margen de memoria comprometida y 640 MiB de VRAM libre tras la carga. La estimación no garantiza que otras aplicaciones conserven ese margen. Las reservas se redondean a expertos completos. En la compilación b13815, el motor añade una posición de protección al tamaño de la caché en GPU cuando la CPU no calcula fallos de caché. La caché en RAM solo incluye las posiciones utilizables. El perfil automático deja 1.536 MiB de margen al dimensionar la GPU y solicita 8 GiB de caché en RAM. La capacidad obtenida puede variar al cambiar los recursos disponibles. Si las condiciones de inicio dejan de cumplirse, Planlock intenta el siguiente perfil validado.

La auditoría contrasta las cuatro continuaciones con el resultado esperado, incluido el arranque en frío. La mediana utiliza las últimas tres. Una pregunta adicional en español verifica que el chat devuelve 55 al sumar los enteros del 1 al 10. Se mide el tiempo hasta el primer texto visible, incluido el tiempo interno de razonamiento. Las demás velocidades proceden de las continuaciones de listas. Los contadores de lectura de Windows incluyen todas las lecturas del proceso entre el envío y el final de una petición. La confirmación de lectura directa se obtiene del registro del motor. El contador por sí solo no mide el tráfico físico exclusivo del NVMe.

### Repetir la prueba de 120B

Para una instalación nueva, usa una carpeta de datos vacía en el NVMe con al menos 65 GiB libres. No necesitas Ollama. Si ya tienes el motor verificado, omite la instalación del motor. La descarga es reanudable con el mismo comando. Cada tramo se comprueba por separado al reanudar y el archivo final se compara con el SHA-256 completo antes de publicarse. En arranques posteriores se revisan el registro, el tamaño, la fecha de modificación y la cabecera. Para volver a verificar los 63,4 GB completos, repite el comando de descarga en el mismo directorio.

```powershell
$D = Join-Path $env:TEMP 'Planlock-120B'
python engine19.py "$D\engine"
python fetch120.py "$D\120b" --workers 12
python gpt120.py $D "$D\120b" equilibrado ligero intermedio automatico --wait 1200
python lanzar.py $D --modelo gpt120
```

Para repetir la calibración, indica una carpeta de salida nueva y conserva la anterior. Al validar los resultados puedes copiar los cuatro registros JSON y selection.json a la carpeta 120b del modelo. Los registros de texto del motor pueden contener rutas locales. El ZIP de resultados los excluye.

La comprobación de resultados ya medidos funciona en cualquier equipo con Python 3.10 o posterior. En el paquete de resultados se ejecuta desde E019.

```sh
python -m unittest test_local test_120b
python gpt120.py ../data ../data/120b equilibrado ligero intermedio automatico --audit
```

## Decisión y límites

- Se comparan cuatro solicitudes por ajuste. Se separan la carga del servidor y la primera solicitud. Para los tres ejemplos restantes se informa de la mediana del tiempo hasta el primer texto visible, de la velocidad de generación y del tiempo de respuesta completo. El primer token forma parte de la evaluación de la entrada. Para la velocidad usamos los 23 intervalos posteriores. El campo bruto tps de la primera exploración contabiliza 24 tokens. El auditor recalcula la velocidad de forma uniforme desde la duración de decodificación.
- Las entradas sintéticas son continuaciones de listas de enteros en Python. Se piden 24 tokens, con temperatura cero, semilla fija y sin reutilizar el prefijo. La igualdad de las salidas se contrasta mediante sus huellas. Es una prueba corta de rendimiento. Las preguntas abiertas y el contexto largo necesitan una evaluación propia.
- En Qwen se congela la alternativa válida con menor mediana de tiempo de respuesta. Después se ejecuta primero esa alternativa y luego el control automático en procesos nuevos, con otras entradas. Para seleccionarla localmente exigimos igualdad de salidas, al menos un 5 % de ahorro de tiempo en ambas comparaciones, mejora en los tres pares nuevos y que la mediana del primer token no empeore más del 5 %. Una ronda de comprobación en el mismo PC no establece una mejora general.
- En esta compilación de llama.cpp la capa de salida cuenta dentro de la opción de capas en GPU. La exploración inicial usó una estimación por bloques internos. El auditor conserva ese cálculo para reproducir los registros antiguos. La versión 2 del plan calcula por separado salida, bloques y caché KV. Contrasta los tamaños con el registro del motor. El conjunto de propuestas de una nueva ejecución puede cambiar.
- Se contrasta el modo mmap con el modo none para el reparto elegido. El lanzador usa el segundo si deja más de 1 GiB adicional disponible sin aumentar la duración más del 5 %. Las cifras de memoria libre son muestras de Windows y del controlador al completar las solicitudes. Incluyen otros procesos y cachés. No representan un pico exacto de memoria privada.
- En GPT-OSS 20B se compara el ajuste automático con 6.144 MiB solicitados de caché de expertos en GPU y 2.048 MiB en RAM. Se activa la lectura directa en esta última prueba. Los tamaños efectivos los registra el motor. El modelo completo cabe en esta GPU. Forzar tres niveles comprueba la capacidad de ejecución y su coste, sin medir la velocidad de un modelo de 120B.
- El inventario y los ensayos antiguos de Ollama se guardan aparte. Ninguna de sus cuatro configuraciones completó las mediciones con margen suficiente. No se mezclan esos tiempos con los de Vulkan. La prueba de disco emplea lectura sin búfer de Windows sobre matrices reales de expertos y rutas sintéticas. La velocidad de lectura no es una tasa de generación.

## Reproducir la auditoría sin cargar modelos

En el ZIP, abre una terminal en la carpeta **E019** y usa el directorio hermano **data**. Las pruebas y auditorías se ejecutan sin acceder a Internet y sin GPU.

```sh
python -m unittest test_local
python audit19.py ../data/pilot
python report19.py ../data/qwen
python report19.py ../data/qwen --verification ../data/check
python report19.py ../data/moe
python -c "from lowram19 import compare; from pathlib import Path; print(compare(Path('../data'))['extra_ram_free_gib'])"
```

## Repetir las mediciones

El ZIP contiene las fuentes y los datos. Mantiene fuera los pesos y los ejecutables. En este PC el motor y la copia adaptada ya están en la carpeta de datos. Para otra instalación compatible, usa una carpeta de salida nueva. Se requieren los modelos instalados en Ollama y la misma versión de sus pesos, Windows x64, Python 3.10 o posterior, nvidia-smi y Vulkan. Solo el inventario inicial requiere la API local de Ollama activa.

```powershell
$D = '..\nuevos-datos'
New-Item -ItemType Directory -Path $D
python inventory19.py "$D\inventory.json"
python engine19.py "$D\engine"
$exe = "$D\engine\llama-server.exe"
python native19.py $exe "$D\inventory.json" "$D\qwen"
python verify19.py $exe "$D\qwen" "$D\check"
python lowram19.py $D
python repack19.py "$D\gpt20.gguf"
python native19.py $exe "$D\inventory.json" "$D\moe" --moe --copy "$D\gpt20.gguf"
python lanzar.py $D
```

La primera preparación descarga [el motor oficial de llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13815) y la cabecera de referencia de [ggml-org para GPT-OSS 20B](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF). Se verifican ambos archivos antes de usarlos. La adaptación crea un archivo adicional de unos 12,85 GiB y conserva los 459 tensores, sus tipos originales y todos sus bytes. Adapta el vocabulario, los metadatos y los nombres para el motor. No modifica los archivos de Ollama. Las respuestas del modelo adaptado no se han comparado con las de Ollama.

El ajuste por emisión de expertos y la lectura directa pertenecen a [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13815/docs/moe-cache.md). Planlock ensaya y selecciona configuraciones, comprueba los resultados y conserva las mediciones para volver a usarlas.
