# Reconocimiento Facial con Deep Learning
Aplicación de detección y reconocimiento facial en tiempo real usando:
- OpenCV DNN (SSD con modelo Caffe) para detectar caras.
- TensorFlow/Keras (MobileNetV2 + capa de clasificación) para reconocer identidades.

La app está pensada para ejecutarse en Windows con los `.bat` dentro de `app/`, usando el entorno virtual ubicado en `..\venv`.

## Estructura del proyecto
```text
app/
├─ dataset/                     # Caras recortadas por clase/persona (entrada del entrenamiento)
├─ models/
│  ├─ deploy.prototxt           # Arquitectura SSD (detector de caras)
│  ├─ res10_300x300_ssd_iter_140000.caffemodel
│  ├─ face_classifier.h5        # Modelo entrenado de reconocimiento
│  └─ labels.json               # Mapeo id_clase -> nombre
├─ raw_images/                  # Imágenes originales por persona
├─ scripts/
│  ├─ data_collection.py        # Captura con webcam y guarda en raw_images/
│  ├─ process_images.py         # Detecta/recorta caras de raw_images a dataset/
│  ├─ train_model.py            # Entrena clasificador y genera .h5 + labels.json
│  └─ face_app.py               # Reconocimiento en tiempo real con webcam
├─ capture.bat                  # Ejecuta data_collection.py
├─ process_raw.bat              # Ejecuta process_images.py
├─ train.bat                    # Ejecuta train_model.py
└─ face_app.bat                 # Ejecuta face_app.py
```

## Requisitos e instalación
## 1) Requisitos previos
- Python 3.x instalado.
- `pip` actualizado.
- Webcam funcional.
- Archivos del detector SSD en `app/models/`:
  - `deploy.prototxt`
  - `res10_300x300_ssd_iter_140000.caffemodel`

## 2) Crear el entorno virtual (una sola vez)
Desde la carpeta raíz del proyecto (`deepLearning`):
```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install numpy opencv-python tensorflow
```
## 3) Comandos de instalación de paquetes necesarios
Si ya tienes el entorno virtual creado, ejecuta:
```powershell
.\venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install numpy opencv-python tensorflow
```

Verificación rápida de dependencias:
```powershell
python -c "import cv2, numpy, tensorflow as tf; print('OK ->', cv2.__version__, numpy.__version__, tf.__version__)"
```

## 4) Verificar la ruta esperada por los `.bat`
Los `.bat` llaman explícitamente a:
`..\venv\Scripts\python.exe`

Por eso deben ejecutarse desde la carpeta `app/` y el entorno virtual debe existir en la carpeta padre (`deepLearning/venv`).

## Flujo de trabajo completo
Nota: en este proyecto el archivo es `process_raw.bat` (si te refieres a `raw_image.bat`, corresponde a este paso de procesado de imágenes raw).

## Opción A (flujo recomendado con imágenes ya incluidas en el repo)
1. Ejecuta `process_raw.bat`
   - Recorre `raw_images/`.
   - Detecta y recorta caras.
   - Guarda resultados en `dataset/<persona>/`.
2. Ejecuta `train.bat`
   - Entrena el clasificador con Data Augmentation.
   - Genera/actualiza:
     - `models/face_classifier.h5`
     - `models/labels.json`
3. Ejecuta `face_app.bat`
   - Carga detector SSD + clasificador entrenado.
   - Abre la webcam y muestra nombre + probabilidad por rostro detectado.
## Opción B (extra opcional: capturar nuevas personas con webcam)
Si quieres ampliar el dataset con nuevas caras, usa este flujo extra:
1. Ejecuta `capture.bat`
   - Pide el nombre de la persona.
   - Abre la webcam y guarda caras en `raw_images/<persona>/`.
2. Ejecuta `process_raw.bat`
3. Ejecuta `train.bat`
4. Ejecuta `face_app.bat`

## Qué hace cada `.bat`
- `capture.bat` (opcional/extra) → `scripts/data_collection.py`
- `process_raw.bat` → `scripts/process_images.py`
- `train.bat` → `scripts/train_model.py`
- `face_app.bat` → `scripts/face_app.py`

## Salidas importantes
- `dataset/<persona>/...`: caras listas para entrenamiento.
- `models/face_classifier.h5`: modelo de reconocimiento.
- `models/labels.json`: etiquetas usadas al predecir.

## Problemas comunes
- Error de Python no encontrado:
  - Confirma que existe `..\venv\Scripts\python.exe` relativo a `app/`.
- Error al cargar modelos SSD:
  - Verifica `deploy.prototxt` y `res10_300x300_ssd_iter_140000.caffemodel` en `models/`.
- `face_app.bat` falla por modelo inexistente:
  - Ejecuta antes `train.bat` para generar `face_classifier.h5` y `labels.json`.
- Cámara no abre:
  - Cierra otras apps que estén usando la webcam y revisa permisos del sistema.
