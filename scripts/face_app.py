import cv2
import os
import numpy as np
import tensorflow as tf
import json

# Configuración de rutas
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# 1. Cargar el detector de caras (SSD)
PROTO_PATH = os.path.join(MODELS_DIR, 'deploy.prototxt')
CAFFE_PATH = os.path.join(MODELS_DIR, 'res10_300x300_ssd_iter_140000.caffemodel')
face_net = cv2.dnn.readNetFromCaffe(PROTO_PATH, CAFFE_PATH)

# 2. Cargar el clasificador entrenado (Keras) y las etiquetas
MODEL_PATH = os.path.join(MODELS_DIR, 'face_classifier.h5')
classifier = tf.keras.models.load_model(MODEL_PATH)

with open(os.path.join(MODELS_DIR, 'labels.json'), 'r') as f:
    labels = json.load(f)
    # Convertir las llaves de string a int para el mapeo
    labels = {int(k): v for k, v in labels.items()}

print("Modelo y etiquetas cargados correctamente.")
print(f"Identidades conocidas: {list(labels.values())}")

# Parámetros de imagen
IMG_WIDTH, IMG_HEIGHT = 160, 160
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def recognize_faces():
    cap = cv2.VideoCapture(0)
    print("Iniciando webcam... Presiona 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        h, w = frame.shape[:2]
        # Detección de caras con SSD
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        detections = face_net.forward()

        for i in range(0, detections.shape[2]):
            confidence_ssd = detections[0, 0, i, 2]
            if confidence_ssd > 0.5:
                # Obtener coordenadas de la cara
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                # Asegurar que el cuadro esté dentro de los límites
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w, endX), min(h, endY)

                # Extraer y preprocesar la cara para el clasificador Keras
                face = frame[startY:endY, startX:endX]
                if face.size > 0:
                    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                    face_resized = cv2.resize(face_rgb, (IMG_WIDTH, IMG_HEIGHT))
                    # Usar el preprocesamiento de MobileNetV2
                    face_preprocessed = preprocess_input(face_resized.astype(np.float32))
                    face_batch = np.expand_dims(face_preprocessed, axis=0)

                    # Predicción de identidad
                    preds = classifier.predict(face_batch, verbose=0)
                    class_id = np.argmax(preds)
                    probability = preds[0][class_id]
                    name = labels.get(class_id, "Desconocido")

                    # Dibujar resultados
                    color = (0, 255, 0) if name != "Desconocido" else (0, 0, 255)
                    label_text = f"{name}: {probability*100:.1f}%"
                    
                    cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
                    cv2.putText(frame, label_text, (startX, startY - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

        cv2.imshow("Reconocimiento Facial en Tiempo Real", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize_faces()
