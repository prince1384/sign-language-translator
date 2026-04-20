# 🤟 Sign Language Translator using AI

An AI-powered real-time system that converts hand gestures into meaningful sentences using computer vision and deep learning.

---

## 🚀 Features

* 🎥 Real-time hand tracking using MediaPipe
* 🧠 LSTM-based sequence learning model
* 🗣️ Converts gestures into full sentences
* 🌐 Streamlit-based web UI
* 🔊 Optional voice output

---

## 🛠️ Tech Stack

* Python
* PyTorch
* OpenCV
* MediaPipe
* Streamlit
* NumPy

---

## 📂 Project Structure

```
sign_language_project/
│
├── extract_data.py        # Extract landmarks from videos
├── train.py               # Train LSTM model
├── predict_live.py        # Real-time prediction (OpenCV)
├── app.py                 # Streamlit UI
├── sentence_model.pth     # Trained model
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

### 1️⃣ Install dependencies

```
pip install -r requirements.txt
```

### 2️⃣ Run Streamlit UI

```
streamlit run app.py
```

### OR run live detection

```
python predict_live.py
```

---

## 📊 Model Details

* Model: LSTM (sequence model)
* Input: 30 frames of hand landmarks (MediaPipe)
* Output: 4 predefined sentences
* Accuracy: ~70–85%

---

## ✋ Supported Sentences

* HELLO
* HOW ARE YOU
* WHAT IS YOUR NAME
* I LOVE YOU

---

## ⚠️ Limitations

* Works best with same user and environment
* Limited dataset (4 sentences)
* Not a general sign language system

---

## 🔮 Future Scope

* Add more gestures and vocabulary
* Improve accuracy with larger dataset
* Deploy as mobile/web application
* Add multi-user support

---

## 👤 Author

Prince Nadar

---

## ⭐ If you like this project, give it a star!
