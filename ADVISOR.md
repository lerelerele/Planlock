# Planlock Advisor

Planlock puede consultar el catálogo y las estimaciones de [llmfit](https://github.com/AlexsJones/llmfit) (MIT).
Es una integración opcional que puede orientar el orden y las alternativas de los repartos antes del benchmark. La selección final sigue dependiendo exclusivamente de las mediciones de Planlock.
La versión de referencia de esta primera integración es llmfit 1.1.28.

## Instalación

Si no tienes llmfit en el PATH, instálalo en tu entorno de Python:

```sh
python -m pip install llmfit==1.1.28
```

También puedes definir `PLANLOCK_LLMFIT` con la ruta absoluta de su ejecutable.
En Windows, el lanzador reconoce igualmente una instalación local mediante
`pip install --target <PLANLOCK_HOME>/llmfit-1.1.28 llmfit==1.1.28` si contiene
`bin/llmfit.exe`. No es necesario instalar llmfit para ejecutar los modelos con Planlock.
Consulta [los métodos de instalación oficiales](https://github.com/AlexsJones/llmfit#install).

## Comandos

| Comando | Resultado |
| --- | --- |
| `planlock doctor` | Diagnóstico de recursos, motor local y detección de llmfit. |
| `planlock recommend --coding --limit 5` | Selección estimada de modelos para programación. |
| `planlock recommend --use-case reasoning --context 8192` | Recomendaciones de razonamiento con contexto de 8192. |
| `planlock compare openai/gpt-oss-20b openai/gpt-oss-120b` | Compara los modelos exactos del catálogo. |
| `planlock upgrade --ram 128 --models openai/gpt-oss-120b` | Compara la capacidad actual con una ampliación simulada a 128 GiB. |
| `planlock upgrade --profile nvidia-rtx-4090` | Compara con un perfil de hardware de llmfit. |
| `planlock cluster GLM-5.3 --context 8192 --users 8` | Estudia el reparto de variantes vLLM en un clúster ya configurado. |

Todos admiten `--json`. Los nombres de `compare` y `--models` son identificadores del catálogo llmfit, no etiquetas de Ollama.
Por defecto, las recomendaciones se filtran por el motor llama.cpp. Con `--runtime any` pueden consultarse candidatos para otros motores.
Si se suministran modelos explícitos, se devuelven los candidatos del catálogo que satisfagan los demás filtros, incluso cuando su ajuste sea insuficiente.

## Qué significan los resultados

- Los datos se consultan mediante procesos locales y JSON. Planlock incluye la versión de llmfit y conserva los campos `estimate_confidence`, `estimate_basis`, `runnable`, `format` y `measured_tps` del asesor.
- Las recomendaciones pueden incluir modelos que Planlock no pueda cargar. La etiqueta local, si aparece, indica una coincidencia de nombre con el inventario; no comprueba que la cuantización coincida.
- El comando `upgrade` compara la detección actual con una simulación. Cambiar solo el tamaño de RAM o VRAM no cambia automáticamente su ancho de banda. Los perfiles completos permiten describir otro equipo.
- El comando `cluster` necesita una configuración previa de llmfit. Consulta su [guía de clústeres](https://github.com/AlexsJones/llmfit/blob/v1.1.28/docs/cluster.md). Planlock no provisiona, alquila, inicia ni modifica nodos.
- No se descargan modelos, lanzan servidores, comparten benchmarks ni ejecutan los comandos sugeridos por llmfit mediante estos comandos. llmfit puede consultar los proveedores que tengas configurados.
- Para comprobar el modelo y su reparto real, utiliza una etiqueta o ruta GGUF local con `planlock <modelo> --bench`. El informe distingue los consejos de llmfit de los resultados medidos; solo un reparto medido y validado puede ser elegido.

## Guía automática del reparto

En una calibración nueva o una vista previa (`--plan`), Planlock consulta llmfit si reconoce el archivo piloto GPT-OSS 20B/120B o si el usuario vincula explícitamente el GGUF local al identificador de catálogo. Los modelos desconocidos siguen funcionando con el buscador nativo. Ejemplos:

```sh
planlock gpt-oss:20b --plan --json
planlock gpt-oss:20b --bench --refresh
planlock my-model.gguf --advisor-model proveedor/modelo --plan
planlock gpt-oss:20b --bench --no-advisor --refresh
```

La respuesta debe coincidir con el ID, el motor llama.cpp, el formato GGUF, el contexto y un tipo de cuantización reconocido. El vínculo manual es una identificación aportada por el usuario, no una prueba de identidad de los pesos. Se valida el modo ejecutable antes de emplearlo como pista. Las estimaciones no aportan directamente presupuestos de memoria ni argumentos del motor. El planificador calcula los candidatos desde los pesos locales, las opciones del motor y los márgenes de RAM/VRAM observados.

- `gpu`: prioriza, si cabe, el modelo completo en una sola GPU.
- `cpu_only`: añade y prioriza un candidato CPU si cabe en memoria.
- `cpu_offload`: prueba un punto adicional dentro del intervalo de capas viable.
- `moe_offload`: cuando el motor y los pesos admiten la caché de expertos de Planlock, prueba también la variación de RAM manteniendo la caché GPU. Esto no equivale al modo MoE de llmfit.
- `tensor_parallel`: prioriza candidatos con varias GPU si existen; el motor de esta versión reparte capas, no tensores.

Se conservan los candidatos nativos; `--limit` limita cuántos repartos válidos se miden. Si falta llmfit, falla, no coincide la cuantización o considera el modelo no ejecutable, se utiliza la búsqueda nativa sin cambios. En particular, una negativa de llmfit no impide evaluar los repartos GPU/RAM/NVMe de GPT-OSS. La consulta tiene límites de tiempo de 5 s para la versión y 20 s para la recomendación. `--json` registra `placement_advice` y su estado por separado de las mediciones. Los perfiles medidos existentes siguen siendo reutilizables sin volver a consultar llmfit; usa `--refresh` para buscar de nuevo, también al cambiar la política de asesoramiento.

La integración sigue la [especificación JSON de llmfit](https://github.com/AlexsJones/llmfit/blob/v1.1.28/docs/json-output.md).
La versión se incluye porque el esquema de respuesta externo no está versionado.
