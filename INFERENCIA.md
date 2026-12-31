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

## Probar un modelo

Se admiten rutas a un GGUF de texto de un solo archivo y etiquetas locales exactas.
Planlock consulta los modelos de Ollama y la carpeta `PLANLOCK_MODELS`.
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

## Cómo elige

Calcula el espacio para pesos, contexto y márgenes de memoria. Por defecto compara hasta dos repartos válidos.
Confirma las capas y los búferes que declara el motor. En GPT-OSS compatible también prueba la caché de
expertos en GPU y RAM con lectura directa de disco. El tamaño de un archivo mapeado puede superar la RAM residente.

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

## Alcance de esta versión

La prueba física de inferencia se hizo en Windows con una RTX 5080. El reparto entre varias GPU es experimental.
Falta validarlo en servidores y en DGX Spark. Esta versión se limita a texto GGUF compatible con el motor.
Para una exportación concreta de Qwen3.5 crea una copia de texto sin visión ni MTP, comprueba los bytes de los
tensores conservados y deja el original intacto. Reserva espacio adicional equivalente al archivo de origen.
El estudio sobre entrenamiento distribuido tiene pruebas y criterios independientes.
