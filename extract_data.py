import os
import cv2
import numpy as np
from mediapipe.python.solutions import hands as mp_hands

hands = mp_hands.Hands()


DATA_PATH = "data"
OUTPUT_PATH = "processed_data"

os.makedirs(OUTPUT_PATH, exist_ok=True)

labels = os.listdir(DATA_PATH)
label_map = {label: idx for idx, label in enumerate(labels)}

print("Labels:", label_map)

def extract_landmarks(video_path):
    cap = cv2.VideoCapture(video_path)
    sequence = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            landmarks = []

            for lm in hand.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            sequence.append(landmarks)
        else:
            sequence.append([0]*63)

    cap.release()

    # fix length = 30 frames
    if len(sequence) > 30:
        sequence = sequence[:30]
    else:
        while len(sequence) < 30:
            sequence.append([0]*63)

    return np.array(sequence)

X, y = [], []

for label in labels:
    folder = os.path.join(DATA_PATH, label)

    for video in os.listdir(folder):
        path = os.path.join(folder, video)
        print("Processing:", path)

        seq = extract_landmarks(path)
        X.append(seq)
        y.append(label_map[label])

X = np.array(X)
y = np.array(y)

np.save("processed_data/X.npy", X)
np.save("processed_data/y.npy", y)

print("Done!")
print("Shape:", X.shape)