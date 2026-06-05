import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

GESTURES = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E",
    5: "F", 6: "G", 7: "H", 8: "I", 9: "J",
    10: "K", 11: "L", 12: "M", 13: "N", 14: "O"
}

def count_fingers(hand_landmarks):
    tips = [8, 12, 16, 20]
    fingers = []
    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    thumb = 1 if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x else 0
    fingers.insert(0, thumb)
    return fingers

def classify_gesture(fingers):
    total = sum(fingers)
    return GESTURES.get(total, "Unknown")

cap = cv2.VideoCapture(0)

with mp_hands.Hands(min_detection_confidence=0.7,
                    min_tracking_confidence=0.7) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("No webcam found. Exiting.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks,
                                       mp_hands.HAND_CONNECTIONS)
                fingers = count_fingers(hand_landmarks)
                gesture = classify_gesture(fingers)
                cv2.putText(frame, f"Sign: {gesture}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                            (0, 255, 0), 3)

        cv2.imshow("ISL Recognition - Press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()