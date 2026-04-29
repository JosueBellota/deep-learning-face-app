# Reconocimiento Facial con Deep Learning

Este prototipo implementa un sistema unificado de detección y reconocimiento facial utilizando OpenCV (SSD) y TensorFlow/Keras (CNN).

## Estructura del Proyecto

- `dataset/`: Contiene las caras ya detectadas y recortadas, organizadas por carpetas (clases). Es la fuente para el entrenamiento.
- `raw_images/`: Carpeta para depositar fotos originales (completas). El script de procesamiento extraerá las caras de aquí.
- `models/`: Almacena los archivos de arquitectura SSD (`.prototxt`), los pesos Caffe (`.caffemodel`), el modelo final entrenado (`.h5`) y las etiquetas de clase.
- `scripts/`: Carpeta interna con la lógica en Python.

## Flujo de Trabajo (Uso de los .bat)

Para usar la aplicación, sigue este orden:

1. **`capture.bat`**: Abre la webcam para capturar fotos de una nueva persona en tiempo real. Guarda las caras detectadas directamente en `raw_images/`.
2. **`process_raw.bat`**: Si has añadido fotos manualmente a `raw_images/` (por ejemplo, descargadas de internet), ejecuta este archivo. Escaneará las fotos, detectará las caras y las guardará recortadas en `dataset/`.
3. **`train.bat`**: Toma todas las caras de `dataset/`, aplica Data Augmentation y entrena la Red Neuronal Convolucional (CNN). Al finalizar, genera el archivo `models/face_classifier.h5`.

## Requisitos
- Python 3.x
- OpenCV (`cv2`)
- TensorFlow / Keras
- NumPy

---
*Nota: Este proyecto está diseñado para ser modular y escalable hacia su integración con ROS2 en sistemas robóticos.*
