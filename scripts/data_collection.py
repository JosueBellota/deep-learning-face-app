import cv2
import os
import numpy as np

# Ajuste de rutas para estar en scripts/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTO_PATH = os.path.join(BASE_DIR, 'models', 'deploy.prototxt')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'res10_300x300_ssd_iter_140000.caffemodel')
net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)

def capture_faces(person_name, count=100):
    save_path = os.path.join(BASE_DIR, 'raw_images', person_name)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    cap = cv2.VideoCapture(0)
    img_id = 0
    print(f"Capturando caras para: {person_name}. Presiona 'q' para salir.")

    while img_id < count:
        ret, frame = cap.read()
        if not ret: break
        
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
                    img_id += 1
                    file_name = os.path.join(save_path, f"face_{img_id}.jpg")
                    cv2.imwrite(file_name, face)
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                    cv2.putText(frame, f"{img_id}/{count}", (startX, startY-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

        cv2.imshow("Captura de Caras", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Captura finalizada. Imágenes guardadas en {save_path}")

if __name__ == "__main__":
    name = input("Introduce el nombre de la persona: ")
    capture_faces(name)
