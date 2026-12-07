# Entrega de Teoría de Aprendizaje de Máquinas

Aplicación local en Streamlit para experimentar con reconocimiento de dígitos, regresión, pronóstico de series de tiempo y consulta de documentos técnicos.

## Autores

- Juan José García Trujillo
- Phillip Santiago Adarmes Aldana

## Qué incluye la aplicación

| Sección | Qué permite hacer |
| --- | --- |
| Red densa | Entrenar y validar una MLP para reconocer dígitos de MNIST. |
| Convolucional | Entrenar una CNN, compararla con la MLP, visualizar filtros y mapas de activación, y reconocer dígitos en imágenes propias. |
| Regresión | Estimar una temperatura en °C a partir de una lectura de sensor mediante regresión lineal con datos simulados. |
| Series de tiempo | Comparar DNN, RNN, LSTM y GRU sobre un coseno y una demanda eléctrica simulada. Usa ventanas de 1.000 muestras, predice bloques de 200 y muestra el error directo y recursivo. |
| Agente | Hacer preguntas de electricidad sobre un PDF cargado. Las respuestas usan el documento activo e incluyen fuentes cuando hay evidencia. |

## Ejecutar la aplicación

Desde la raíz del repositorio, entra a la carpeta de la aplicación, instala las dependencias y abre Streamlit. Ejecuta estos comandos con tu entorno virtual activo.

```bash
cd "Red Densa - Convoluicionales - Agente"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Abre la dirección que muestra Streamlit, normalmente `http://localhost:8501`.

### Reconocimiento de dígitos

La primera ejecución de entrenamiento descarga MNIST. La validación cruzada estratificada usa las 60.000 imágenes de desarrollo y selecciona las épocas de entrenamiento. Las 10.000 imágenes oficiales de prueba se reservan para la evaluación final. La vista **Reconocimiento general** procesa imágenes con un dígito individual y muestra la imagen de 28 × 28 que recibe el modelo.

### Agente con Ollama

Con el servicio local de Ollama activo, instala las dependencias adicionales y descarga los dos modelos desde la carpeta de la aplicación.

```bash
python -m pip install -r requirements-agente.txt
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
```

En la pestaña **Agente**, carga un PDF con texto seleccionable de hasta 20 MB y pulsa **Preparar documento**. La aplicación recupera fragmentos relevantes, responde a preguntas del ámbito eléctrico e indica cuándo la evidencia del documento es insuficiente. Los PDF escaneados requieren OCR previo.

## Estructura

- `Red Densa - Convoluicionales - Agente/` contiene la app, los módulos de series de tiempo y consulta de PDF, y sus dependencias.
- `Actividades_en_clase/` contiene el cuaderno de perceptrones y series de tiempo.
- `Talleres/` y `Parcial/` reúnen el material académico de la entrega.

La aplicación descarga MNIST en `data/` y guarda los pesos y las métricas en `models/` y `resultados/` dentro de su carpeta. Estos archivos se generan localmente.
