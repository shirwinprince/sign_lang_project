import cv2
import mediapipe as mp
import joblib
import numpy as np
import time

# Load your trained model
model = joblib.load("models/number_model.pkl")

# MediaPipe imports for Tasks API
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2  # Important for drawing

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

# Path to the downloaded model file
model_path = 'hand_landmarker.task'  # Make sure this file is in your project folder

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

# For drawing
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Timestamp for video mode
        timestamp_ms = int(time.time() * 1000)
        
        # Detect hands
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        
        if result.hand_landmarks:  # List of hands detected
            for hand_landmarks in result.hand_landmarks:  # hand_landmarks is list of 21 landmarks
                # Extract features (x, y normalized)
                features = []
                for lm in hand_landmarks:
                    features.extend([lm.x, lm.y])  # Add lm.z if your model was trained with it
                
                # Predict
                prediction = model.predict([features])[0]
                confidence = np.max(model.predict_proba([features])) * 100
                
                # Convert to NormalizedLandmarkList for drawing
                hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
                hand_landmarks_proto.landmark.extend([
                    landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z) for lm in hand_landmarks
                ])
                
                # Draw landmarks and connections
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks_proto,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
                
                # Display prediction
                cv2.putText(
                    frame,
                    f"Number: {prediction} ({confidence:.2f}%)",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
        
        cv2.imshow("Sign Number Recognition", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break

cap.release()
cv2.destroyAllWindows()