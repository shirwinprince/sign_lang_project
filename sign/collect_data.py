import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

label = input("Enter number label (0-9): ")

os.makedirs("data", exist_ok=True)
file_path = "data/numbers.csv"

file = open(file_path, "a", newline="")
writer = csv.writer(file)

count = 0

print("👉 Click on CAMERA window")
print("👉 Press 's' to save | 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.putText(
        frame,
        f"Label: {label} | Saved: {count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Collect Data", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        if result.multi_hand_landmarks:
            landmarks = []
            for lm in result.multi_hand_landmarks[0].landmark:
                landmarks.extend([lm.x, lm.y])
            landmarks.append(label)
            writer.writerow(landmarks)
            count += 1
            print(f"Saved sample {count}")
        else:
            print("❌ No hand detected – not saved")

    elif key == ord('q'):
        break

file.close()
cap.release()
cv2.destroyAllWindows()

print(f"Total samples saved for label {label}: {count}")
