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

Si aún no sabes qué modelo elegir, el [asesor opcional llmfit](ADVISOR.md) añade
`planlock recommend`, `planlock compare`, `planlock upgrade`, `planlock doctor` y
`planlock cluster`. Los resultados son estimaciones o mediciones externas a Planlock.
En una calibración nueva puede orientar los candidatos para los archivos piloto reconocidos
o para un GGUF vinculado explícitamente mediante `--advisor-model proveedor/modelo`.
El benchmark real sigue decidiendo. `--no-advisor --refresh` permite recalibrar sin consultar llmfit.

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
| `planlock gpt-oss:20b --ask "¿Cuánto es 7 + 8?"` | Ejecuta una pregunta y cierra el motor. |
| `planlock gpt-oss:20b --bench --json` | Entrega los resultados para automatización. |

Con solo el nombre, Planlock mide y pregunta si quieres ejecutar el modelo. Cada pregunta es independiente.
Pulsa Intro en una línea vacía para salir. En una terminal sin entrada interactiva omite la pregunta de inicio.

## Cómo elige

Calcula el espacio para pesos, contexto y márgenes de memoria. Por defecto compara hasta dos repartos válidos.
Confirma las capas y los búferes que declara el motor. En GPT-OSS compatible también prueba la caché de
expertos en GPU y RAM con lectura directa de disco. El tamaño de un archivo mapeado puede superar la RAM residente.

Después de un calentamiento, mide dos continuaciones numéricas de 16 tokens con contexto de 2048.
Compara las salidas entre repartos y elige la menor mediana del tiempo de respuesta, sin contar la carga.
`--metric generation` prioriza tokens por segundo. Es una prueba corta de rendimiento. La calidad del chat
y las cargas largas requieren evaluaciones específicas.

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
