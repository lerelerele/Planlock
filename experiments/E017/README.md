# E0.17 · Referencia de inferencia con una GPU

La prueba utiliza Ollama en la interfaz local de bucle invertido y el modelo ya instalado `qwen3.5:4b` con cuantización Q4_K_M. No instala ni descarga modelos. La carga sintética consiste en listas cortas de enteros. Esta prueba evalúa latencia de servicio y velocidad, sin evaluar la calidad de las respuestas.

```sh
python -m unittest test_baseline
python baseline.py ../../../Planlock-datos/E017/otra-medicion.json
```

Se necesita una carpeta de salida existente, un nombre de archivo nuevo, una única GPU NVIDIA visible y el servidor local de Ollama sin modelos cargados. Como precaución, el guion revisa varias lecturas de ocupación y memoria libre y se detiene si el dispositivo está ocupado. Solo descarga de memoria el modelo que pidió para esta prueba.

Se separan la primera petición con el modelo descargado de la memoria, una petición de calentamiento y 20 peticiones consecutivas en caliente. La ventana configurada es de 4.096 tokens. Los mensajes son breves y distintos, con un máximo de 64 tokens de salida, temperatura cero y razonamiento desactivado. El tiempo hasta la primera respuesta visible incluye el transporte local y la preparación de la entrada. La generación se calcula con el recuento y la duración de decodificación devueltos por Ollama. El percentil 95 usa el rango entero superior.

La residencia comunicada por el motor no equivale al pico de VRAM de todo el sistema. Esta referencia no establece el contexto máximo sostenible ni demuestra una mejora por Planlock. Conservar el identificador de los pesos, cuantización, versión, entradas y opciones al comparar otro equipo.
