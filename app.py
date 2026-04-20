import streamlit as st
import cv2
import torch
import numpy as np
import mediapipe as mp
from collections import deque, Counter

# ===== Model =====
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

model = LSTMModel()
model.load_state_dict(torch.load("sentence_model.pth"))
model.eval()

labels = ["HELLO", "HOW_ARE_YOU", "WHAT_IS_YOUR_NAME", "I_LOVE_YOU"]

# ===== MediaPipe =====
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands()

# ===== Streamlit UI =====
st.title("🤟 Sign Language Translator")
st.write("Show hand gesture to predict sentence")

start = st.button("Start Camera")

frame_window = st.image([])

sequence = deque(maxlen=30)
pred_buffer = deque(maxlen=8)
prediction = ""

if start:
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            st.write("Camera error")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            x_vals = [lm.x for lm in hand.landmark]
            y_vals = [lm.y for lm in hand.landmark]
            min_x, min_y = min(x_vals), min(y_vals)

            landmarks = []
            for lm in hand.landmark:
                landmarks.extend([lm.x - min_x, lm.y - min_y, lm.z])

            sequence.append(landmarks)

        # Prediction
        if len(sequence) == 30:
            input_data = torch.tensor([list(sequence)], dtype=torch.float32)

            with torch.no_grad():
                output = model(input_data)
                probs = torch.softmax(output, dim=1)
                confidence, pred = torch.max(probs, dim=1)

            if confidence.item() > 0.5:
                pred_buffer.append(pred.item())

            if len(pred_buffer) == 8:
                final_pred = Counter(pred_buffer).most_common(1)[0][0]
                prediction = labels[final_pred]
                pred_buffer.clear()

        # Display prediction
        cv2.putText(frame, prediction, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

        frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()