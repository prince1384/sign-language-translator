import cv2
import torch
import numpy as np
import mediapipe as mp
from collections import deque, Counter
import pyttsx3

# ===== Voice Engine =====
engine = pyttsx3.init()

# ===== Model (MATCH TRAINING EXACTLY) =====
class LSTMModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(63, 128, batch_first=True)
        self.fc1 = torch.nn.Linear(128, 64)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(0.3)
        self.fc2 = torch.nn.Linear(64, 4)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        x = self.relu(self.fc1(hidden[-1]))
        x = self.dropout(x)
        return self.fc2(x)

# ===== Load Model =====
model = LSTMModel()
model.load_state_dict(torch.load("sentence_model.pth"))
model.eval()

labels = ["HELLO", "HOW_ARE_YOU", "WHAT_IS_YOUR_NAME", "I_LOVE_YOU"]

# ===== MediaPipe =====
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6)

# ===== Webcam =====
cap = cv2.VideoCapture(0)

sequence = deque(maxlen=30)
pred_buffer = deque(maxlen=8)

prediction = ""
display_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ===== Title =====
    cv2.putText(frame, "Sign Language Translator", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]

        # Draw landmarks
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        # ===== NORMALIZATION =====
        x_vals = [lm.x for lm in hand.landmark]
        y_vals = [lm.y for lm in hand.landmark]
        min_x, min_y = min(x_vals), min(y_vals)

        landmarks = []
        for lm in hand.landmark:
            landmarks.extend([
                lm.x - min_x,
                lm.y - min_y,
                lm.z
            ])

        sequence.append(landmarks)

    # ===== Prediction =====
    if len(sequence) == 30:
        input_data = torch.tensor([list(sequence)], dtype=torch.float32)

        with torch.no_grad():
            output = model(input_data)
            probs = torch.softmax(output, dim=1)
            confidence, pred = torch.max(probs, dim=1)

        # Accept prediction if confident
        if confidence.item() > 0.5:
            pred_buffer.append(pred.item())

        # Majority voting
        if len(pred_buffer) == 8:
            final_pred = Counter(pred_buffer).most_common(1)[0][0]
            prediction = labels[final_pred]

            pred_buffer.clear()
            display_counter = 20  # display for some frames

    # ===== Display =====
    if display_counter > 0:
        cv2.putText(frame, prediction, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

        # Speak once
        if display_counter == 20:
            engine.say(prediction)
            engine.runAndWait()

        display_counter -= 1

    # ===== Instructions =====
    cv2.putText(frame, "Show gesture clearly", (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (200, 200, 200), 1)

    cv2.imshow("Sign Language", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()