import cv2
import os
import numpy as np

# Configuración
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, 'raw_images')
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
PROTO_PATH = os.path.join(BASE_DIR, 'models', 'deploy.prototxt')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'res10_300x300_ssd_iter_140000.caffemodel')

# Cargar detector SSD
net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)

def process_raw_images():
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)

    for person_name in os.listdir(RAW_DIR):
        person_raw_path = os.path.join(RAW_DIR, person_name)
        if not os.path.isdir(person_raw_path): continue

        person_dataset_path = os.path.join(DATASET_DIR, person_name)
        if not os.path.exists(person_dataset_path):
            os.makedirs(person_dataset_path)

        print(f"Procesando: {person_name}...")
        
        for img_name in os.listdir(person_raw_path):
            img_path = os.path.join(person_raw_path, img_name)
            frame = cv2.imread(img_path)
            if frame is None: continue

            h, w = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
            net.setInput(blob)
            detections = net.forward()

            for i in range(0, detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > 0.5:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (startX, startY, endX, endY) = box.astype("int")
                    
                    startX, startY = max(0, startX), max(0, startY)
                    endX, endY = min(w, endX), min(h, endY)
                    
                    face = frame[startY:endY, startX:endX]
                    if face.size > 0:
                        # Guardar la cara detectada en el dataset
                        target_path = os.path.join(person_dataset_path, img_name)
                        cv2.imwrite(target_path, face)
                        break # Solo una cara por imagen raw

    print("Procesamiento completado.")

if __name__ == "__main__":
    process_raw_images()
