# Planlock para inferencia local

Abre `Abrir-Planlock.cmd` en Windows y escribe un comando en la consola que aparece.

```console
planlock --list
planlock gpt-oss:20b
```

En PowerShell, desde el repositorio, también puedes usar `.\planlock.cmd gpt-oss:20b`.
En otros sistemas con Python 3.10 o posterior, usa `python -m planlock` desde el repositorio o instala
el comando con `python -m pip install .`. El lanzador necesita un motor compatible con llama.cpp.
En Windows x64, `planlock --setup` permite instalar la versión Vulkan b13815 con verificación SHA-256.
Para seleccionar otro ejecutable, define `PLANLOCK_SERVER` con la ruta de `llama-server`.

### Instalar en Windows sin descargar el repositorio

Hace falta Python 3.10 o posterior. Este enlace instala la rama de desarrollo.

```console
py -m pip install "https://github.com/lerelerele/planlock/archive/refs/heads/claude/nice-allen-k0arhm.zip"
py -m planlock --setup
py -m planlock --list
```

`py -m planlock` funciona aunque Windows no encuentre la orden `planlock`. Para actualizar, repite la primera orden
con `--force-reinstall`.

## Probar un modelo

Se admiten rutas a un GGUF de texto de un solo archivo y etiquetas locales exactas.
Planlock consulta los modelos de Ollama, incluidos los `hf.co/` de Hugging Face, y la carpeta `PLANLOCK_MODELS`.
El archivo `familia/variante.gguf` se puede pedir como `familia:variante`.
El inventario indica disponibilidad. La compatibilidad se verifica al cargar.
Solo `--pull` solicita al cliente local de Ollama que descargue una etiqueta ausente.
El chat usa la plantilla del GGUF. Las personalizaciones externas de Ollama pueden diferir.

| Comando | Resultado |
|---|---|
| `planlock gpt-oss:120b --plan` | Estima repartos sin cargar pesos. |
| `planlock qwen2.5-coder:14b --bench` | Muestra la medición y sale. |
| `planlock gpt-oss:20b --refresh --rounds 5` | Vuelve a calibrar con cinco repeticiones por reparto. |
| `planlock gpt-oss:20b --profile chat` | Elige el reparto más rápido para chat. |
| `planlock gpt-oss:20b --verify` | Lee todos los pesos y comprueba su huella y su precisión. |
| `planlock gpt-oss:20b --ask "¿Cuánto es 7 + 8?"` | Ejecuta una pregunta y cierra el motor. |
| `planlock gpt-oss:20b --bench --json` | Entrega los resultados para automatización. |

Con solo el nombre, Planlock mide y pregunta si quieres ejecutar el modelo. Cada pregunta es independiente.
Pulsa Intro en una línea vacía para salir. En una terminal sin entrada interactiva omite la pregunta de inicio.

## El chat

Recuerda la conversación hasta que sales. `/nueva` empieza otra e Intro sin texto termina. No se guarda en el disco.
El contexto por defecto es de 8192 tokens, o el máximo del modelo si es menor. Cuando se llena, Planlock avisa y olvida
lo más antiguo. Con `--context` cabe más, si hay memoria.

## Cómo elige

Calcula el espacio para pesos, contexto y márgenes de memoria. Por defecto compara hasta dos repartos válidos.
Confirma las capas y los búferes que declara el motor. En GPT-OSS y en los Qwen MoE también prueba la caché de
expertos en GPU y RAM con lectura directa de disco. El tamaño de un archivo mapeado puede superar la RAM residente.

El motor empieza leyendo la entrada en bloques de 128 tokens para ahorrar memoria. Con el reparto más rápido por
capas prueba después bloques de 512, 1024 y 2048, si caben en la GPU, y se queda con el más rápido. Así contesta
antes con textos largos. Por defecto son hasta cinco cargas: dos repartos y tres tamaños de lectura. No prueba los
tamaños con `--profile chat`, con `--limit 1`, con la caché de expertos ni solo con CPU.

En los Qwen MoE la caché de GPU usa la VRAM libre, hasta el 80 % de los expertos. La de RAM intenta guardar el
resto, hasta 12 GiB, y lo que no cabe se lee del disco. GPT-OSS conserva los tamaños medidos en E0.19. Por
defecto se miden dos repartos, uno por capas y otro con caché. Con `--limit 3` se prueba también una caché menor.

Tras medir un reparto con caché, Planlock espera a que el motor publique sus contadores. Muestra los expertos que
ya estaban en la GPU, los recuperados de la RAM y lo leído del disco. Si el motor reservó la caché y no la usó,
descarta ese reparto.

Los expertos pueden estar en NVFP4 o combinar precisiones entre capas. Un GGUF en NVFP4 convertido con una
versión antigua puede carecer de sus factores de escala. En ese caso el motor lo rechaza y hay que convertirlo de
nuevo. Los archivos Qwen3.5 MoE exportados por Ollama no se han probado.

Con cada reparto ya cargado hace dos continuaciones numéricas de control y mide tres usos.

| Perfil | Entrada | Salida |
|---|---|---|
| `chat` | Una pregunta corta | 48 tokens |
| `codigo` | Un módulo que ocupa el 35 % del contexto, hasta 3.000 tokens | 48 tokens |
| `documentos` | Un documento que ocupa el 65 % del contexto, hasta 6.000 tokens | 24 tokens |
| `auto` | Los tres usos, con el mismo peso | |

Elige la menor mediana del tiempo de respuesta, sin contar la carga. `--metric generation` prioriza tokens
por segundo. Con `auto` se guardan los tres usos, de modo que cambiar después de perfil no repite la medición.
Si pides un perfil concreto desde el principio, solo mide ese uso. Los textos son fijos y públicos.
Planlock no observa tus consultas para elegir el perfil.

Los repartos deben dar la misma respuesta en el control numérico. Las respuestas largas pueden cambiar entre
dispositivos por redondeo, así que esas diferencias se cuentan y se muestran, sin descartar el reparto.
Son pruebas de rendimiento. La calidad de las respuestas requiere evaluaciones específicas.

## Integridad de los pesos

La primera vez que se mide un archivo, Planlock lo lee entero y calcula su SHA-256. En los modelos de Ollama
lo compara con la huella de su manifiesto. En los demás puedes indicar la oficial con `--sha256`. Sin
referencia, guarda la huella para detectar cambios posteriores, pero no puede saber si el original era correcto.
La comprobación solo se repite si cambia el archivo o usas `--verify`.

También muestra la precisión de los tensores del archivo. Si el nombre pide BF16, F16, F32, MXFP4, NVFP4 o un
tipo como Q8_0 y los pesos están sobre todo en otro, se detiene salvo que añadas `--accept-precision`. Las
recetas mixtas como Q4_K_M solo generan un aviso. Planlock no recuantiza los pesos.

Guarda perfiles en `PLANLOCK_HOME` (por defecto `~/.planlock`, o `Planlock-datos/cli` en el entorno de pruebas E019).
Revisa el modelo, la CPU, la RAM total, las GPU, los controladores detectados, el motor y los parámetros
de prueba antes de reutilizarlos. Vuelve a comprobar la memoria libre antes de cargar.
Los perfiles contienen medidas y huellas de las respuestas de control. Las conversaciones se mantienen fuera del perfil.

## Elección automática de motor

`planlock MODELO` busca Seppia, PolyStrata, Strata, Maya y Magnitude. Si encuentra alguno que conserve la precisión, lo
mide junto a llama.cpp la primera vez y recuerda el resultado. Solo sustituye a llama.cpp un motor que:

- abra ese mismo archivo y guarde la conversación en 16 bits;
- acierte al menos las mismas comprobaciones;
- tarde más de un 5 % menos, con todas sus rondas más rápidas.

En caso de empate se queda con llama.cpp. Si llama.cpp no puede abrir el modelo, usa el más rápido de los demás. Vuelve
a medir cuando cambia el motor, el archivo, el equipo o Planlock. Si un motor rechaza un modelo lo recuerda 30 días, y si
falla durante la medición, uno. `--refresh` lo repite todo. El tiempo de carga no cuenta en la elección.

| Comando | Resultado |
|---|---|
| `planlock MODELO --engine llama.cpp` | Usa llama.cpp sin comparar. |
| `planlock MODELO --engine magnitude` | Abre el modelo con ese motor sin medir. |
| `planlock MODELO --accept-compression` | Admite motores que comprimen la memoria de la conversación. |

Magnitude guarda por defecto esa memoria en 8 bits para las claves y 4 para los valores en casi todos los modelos, y su
servicio no permite cambiarlo. Lo indica su código, no el motor en marcha. Por eso no se elige sin permiso.

## Comparar motores

Planlock puede medir con las mismas pruebas y el mismo reloj cualquier motor local que ofrezca la API de chat de
OpenAI con respuesta en directo. Dos motores no suelen caber a la vez en la GPU, así que se miden de uno en uno.

| Comando | Resultado |
|---|---|
| `planlock qwen3:30b --measure llama.cpp` | Mide el motor de Planlock con su mejor reparto. |
| `planlock MODELO --measure polystrata` | Arranca PolyStrata con ese mismo archivo, lo mide y lo detiene. |
| `planlock MODELO --measure strata` | Igual con Strata, si ya tiene añadido ese archivo. |
| `planlock ARCHIVO.basalt --measure basalt` | Igual con Basalt, que usa su propio formato. |
| `planlock --measure polystrata --served NOMBRE` | Mide un modelo ya instalado en PolyStrata o Strata. |
| `planlock --measure otro=http://127.0.0.1:8080` | Mide un motor que ya has arrancado tú. |
| `planlock --compare` | Muestra juntas las mediciones de este equipo. |

Cierra antes cualquier motor que hayas arrancado tú. Si el motor ofrece varios modelos, elige con `--served`. Si pide
clave, ponla en la variable `PLANLOCK_API_KEY`. Con `--note "KV Q8"` guardas una condición junto a la medición.
Solo se aceptan direcciones de este equipo. Planlock arranca y detiene llama.cpp y los nueve
motores de la sección siguiente. Los demás los arrancas y cierras tú.

### Los otros motores

Deben estar instalados. Planlock no los descarga. Los busca en su carpeta habitual, si su instalador tiene una, y en el
`PATH`. También puedes indicar el programa o la carpeta de cada uno en `PLANLOCK_` seguido de su nombre en mayúsculas,
por ejemplo `PLANLOCK_SEPPIA`. Adamant usa el mismo nombre de programa que Basalt, así que necesita siempre
`PLANLOCK_ADAMANT`. Lo mismo ocurre con Maya en Windows y `PLANLOCK_MAYA`. De Strata hace falta la versión de terminal, que incluye la orden `strata`.

Cada sesión usa un puerto libre local y una clave de un solo uso. Planlock cierra el motor al terminar, con Ctrl+C,
ante un fallo, con poca RAM o con la GPU a 85 °C. Si Windows cierra Planlock a la fuerza, comprueba que el motor no siga
abierto. Planlock no edita su configuración, aunque cada motor puede actualizar sus propios archivos al arrancar.

| | PolyStrata | Strata | Basalt |
|---|---|---|---|
| Archivo | GGUF | GGUF añadido antes a Strata | `.basalt` |
| Memoria de la conversación | `fp16` con un archivo tuyo | La que tengas configurada | `fp16` |
| Mismos pesos que llama.cpp | Sí | Sí, con el mismo archivo | No se puede confirmar |
| GPU | Según sus requisitos | Según sus requisitos | NVIDIA Blackwell (serie RTX 50) |

| | Archivo | Memoria de la conversación | Dónde funciona |
|---|---|---|---|
| Seppia | GGUF de sus modelos | `bf16` | Windows y Linux, RTX 30, 40 y 50 |
| Maya | GGUF de sus modelos | `fp16` | Windows y Linux |
| Magnitude | GGUF que haya encontrado | No la indica | Windows, macOS y Linux |
| Capy | `.ninfer` | `bf16` | Linux, RTX 50 con 16 GB o más |
| NInfer | `.ninfer` | `bf16` | Linux, RTX 5090 o DGX Spark |
| Adamant | `.basalt` | `fp16` | RTX 40. En RTX 30 sus autores no lo han validado |

`fp16` y `bf16` ocupan lo mismo y ninguna comprime la memoria, por lo que Planlock las trata como equivalentes.

**Seppia.** Por defecto comprime los pesos y la memoria. Planlock le pide que conserve la precisión del archivo.

**Maya.** Planlock deduce la familia del modelo por el nombre del archivo y su arquitectura. Si no la reconoce, no arranca.

**Magnitude.** Busca solo los modelos de Ollama, LM Studio, llama.cpp y Hugging Face. Para otra carpeta, usa
`magnitude models folders add CARPETA`. Planlock reconoce el archivo por la misma huella que usa Magnitude. Cierra antes su aplicación, porque solo puede haber una abierta. Usa las opciones
que tengas configuradas y puede actualizarse por su cuenta.

**Capy.** Planlock usa el lanzador que Capy trae para cada modelo y lo elige por el nombre del archivo, así que no lo
cambies. Con una sola tarjeta RTX 50 funcionan Qwen4-35B, NemoChonk, Flash-Next y el 27B de 16 GB. Los demás necesitan dos.

**Claves.** NInfer no admite clave y Magnitude no la pide en este equipo. Maya y Adamant la reciben en la orden de arranque,
donde otros programas de tu equipo pueden verla. En todos los casos el motor solo escucha en tu equipo.

**Strata.** Añade el archivo una sola vez con `strata launch --model-path ARCHIVO`. Planlock busca cuál de sus modelos
usa ese mismo archivo y conserva sus opciones.

**Basalt.** No abre GGUF. Hay que descargar un modelo ya convertido o convertirlo con sus herramientas. Como el formato
es distinto, la tabla lo compara en velocidad sin afirmar que los pesos sean los mismos.

**PolyStrata.** Con un archivo tuyo, Planlock pide la memoria de la conversación en `fp16`, sin comprimir, igual que en llama.cpp. Solo
permite su ajuste automático sin pérdida y se detiene si PolyStrata cambia esa precisión. Con un modelo instalado en
PolyStrata respeta las opciones que tenga y las muestra en la tabla. Si dos motores usan precisiones distintas, avisa.

Los modelos de Ollama se le prestan mediante un enlace temporal, sin copiarlos. PolyStrata guarda en su caché una copia
pequeña del vocabulario y puede buscar sus actualizaciones por su cuenta.

PolyStrata no abre todas las arquitecturas. Admite Qwen3.6, Qwen4 y Gemma 4, entre otras. No admite `gpt-oss` ni los
Qwen3 MoE como `qwen3:30b`. Planlock lo comprueba antes de cargar nada.

### Cómo se compara

Cada uso envía el mismo texto a todos, precedido de un código aleatorio para que no reutilicen una entrada
anterior. El código usa 8.000 caracteres y los documentos 16.000, de modo que el motor necesita un contexto de
8.192 tokens o más. El total se calcula para la misma cantidad de tokens aunque un motor termine antes.
La velocidad sale del reloj de Planlock. Solo el número de tokens procede del motor.

Hay ganador entre motores cuando usan los mismos pesos, la diferencia supera el 5 % y todas sus rondas son más
rápidas. Si los pesos son distintos o desconocidos, la tabla lo advierte. Los pesos son `confirmados` si el motor
indica qué archivo ha cargado y `declarados` si solo lo indicas tú. Planlock solo conoce la precisión de la memoria
de la conversación en los motores que arranca él. Tres preguntas con respuesta única descubren fallos graves, pero no
miden la calidad del modelo.

Para comparar otra configuración de llama.cpp, arranca tu propio `llama-server` y mídelo por su URL.

El comparador se ha probado con llama.cpp en CPU. El arranque y el cierre de PolyStrata, Strata y Basalt se han
probado en Linux con sus servidores reales, pero con motores simulados. Eso comprueba el control y no la velocidad. En
Basalt tampoco se han comprobado su programa compilado ni las opciones de contexto y precisión, que su simulador no
acepta. Falta probar los tres con sus motores reales en una GPU y en Windows.

Seppia, Maya, Magnitude, Capy, NInfer y Adamant solo se han probado con un programa simulado, escrito a partir de su código
y su documentación. Ninguno de los seis se ha ejecutado de verdad todavía.

## Alcance de esta versión

La prueba física de inferencia se hizo en Windows con una RTX 5080. La caché de expertos de Qwen se ha probado con
modelos sintéticos `qwen3moe` y un Vulkan por software, que confirma la carga y la
reserva de memoria. Ese Vulkan no llega a consultar la caché, ni siquiera en MXFP4. Falta probarla con Qwen en una GPU real. El reparto entre varias GPU es experimental.
Falta validarlo en servidores y en DGX Spark. Esta versión se limita a texto GGUF compatible con el motor.
Para una exportación concreta de Qwen3.5 crea una copia de texto sin visión ni MTP, comprueba los bytes de los
tensores conservados y deja el original intacto. Reserva espacio adicional equivalente al archivo de origen.
El estudio sobre entrenamiento distribuido tiene pruebas y criterios independientes.

## Pendiente

- Probar en una GPU y en Windows los nueve motores externos.
- Medir la caché de expertos con Qwen3.6-35B-A3B. Su versión UD-Q4_K_M ocupa 22,7 GB en un solo archivo y, según su
  código o su documentación, la admiten también PolyStrata y Seppia. Con Magnitude no se ha confirmado esa versión.
- Abrir modelos repartidos en varios archivos. Sin eso no funciona Qwen4-35B-A3B de Unsloth, que viene en dos.
- Probar la elección automática con un motor externo real que conserve la precisión.
- Ofrecer un servidor propio y recomendar modelos según el equipo.
