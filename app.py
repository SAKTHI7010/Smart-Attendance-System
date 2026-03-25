import os
import cv2
from ultralytics import YOLO
import sys
import threading
import signal

# Suppress TensorFlow warnings and speed up initialization
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow info messages

try:
    print("Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")
    print("Model loaded successfully!")
    
    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot access webcam. Please ensure your camera is connected.")
        sys.exit(1)
    
    print("Starting detection (press 'q' to quit)...")
    
    # Lazy import DeepFace inside the main loop
    deepface_loaded = False
    DeepFace = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO tracking
        results = model.track(frame, persist=True)

        count = 0

        for r in results:
            boxes = r.boxes

            for box in boxes:
                cls = int(box.cls[0])

                # Class 0 = person
                if cls == 0:
                    count += 1

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    person_img = frame[y1:y2, x1:x2]

                    gender = "Unknown"
                    try:
                        # Lazy load DeepFace on first use
                        if not deepface_loaded:
                            print("Loading DeepFace (this may take a moment)...")
                            from deepface import DeepFace
                            deepface_loaded = True
                        
                        # Analyze gender with timeout
                        gender_result = {"value": "Unknown"}
                        
                        def analyze_gender():
                            try:
                                result = DeepFace.analyze(
                                    person_img,
                                    actions=['gender'],
                                    enforce_detection=False
                                )
                                gender_result["value"] = result[0]['dominant_gender']
                            except Exception as e:
                                gender_result["value"] = "Unknown"
                        
                        thread = threading.Thread(target=analyze_gender, daemon=True)
                        thread.start()
                        thread.join(timeout=5)  # 5 second timeout
                        
                        gender = gender_result["value"]
                        if thread.is_alive():
                            gender = "Timeout"
                    except KeyboardInterrupt:
                        raise
                    except Exception as e:
                        gender = "Unknown"

                    # Tracking ID
                    track_id = int(box.id[0]) if box.id is not None else 0

                    # Draw box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    label = f"ID:{track_id} {gender}"
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 255, 0), 2)

        # Show count
        cv2.putText(frame, f"People Count: {count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 0, 255), 2)

        cv2.imshow("YOLOv8 Face Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Program ended.")

except KeyboardInterrupt:
    print("\nProgram interrupted by user.")
    sys.exit(0)
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)