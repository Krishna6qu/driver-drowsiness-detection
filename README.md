# 🚗 Driver Drowsiness Detection System

A real-time Driver Drowsiness Detection System built using Python, OpenCV, Dlib, and Computer Vision techniques. The system continuously monitors the driver's face through a webcam and detects signs of fatigue such as eye closure, yawning, head tilt, and drowsiness. It provides both audio and desktop notification alerts to help prevent accidents.

---

## 📌 Features

### 👁️ Eye Blink Detection
Detects whether the driver's eyes are open, drowsy, or closed using facial landmarks.

### 😴 Drowsiness Detection
Monitors eye activity across multiple frames to identify fatigue.

### 🚨 Sleeping Detection
Triggers an alarm and desktop notification when eyes remain closed for a dangerous duration.

### 🥱 Yawn Detection
Detects yawning by analyzing mouth landmark distances.

### 🎯 Head Pose Estimation
Tracks head movement and orientation using facial landmarks and OpenCV's `solvePnP()`.

### 👀 Gaze Tracking
Determines whether the driver is looking left, right, or straight ahead.

### 🔊 Audio Alert System
Plays a warning sound when dangerous drowsiness is detected.

### 🖥️ Desktop Notifications
Shows desktop notifications reminding the driver to stay alert.

### 📊 FPS Monitoring
Displays real-time frames per second (FPS) for performance tracking.

---

## 🛠️ Technologies Used

- Python
- OpenCV
- Dlib
- NumPy
- Imutils
- Pygame
- Plyer

---

## 📂 Project Structure

```text
Driver Drowsiness Detection/
│
├── driver_drowsiness_detection.py
├── requirements.txt
├── README.md
├── alert3.mp3
└── shape_predictor_68_face_landmarks.dat
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/Krishna6qu
/driver-drowsiness-detection.git
cd driver-drowsiness-detection
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

```bash
python driver_drowsiness_detection.py
```

Press **ESC** to close the application.

---

## 🧠 How It Works

1. Captures video frames from the webcam.
2. Detects faces using Dlib's face detector.
3. Extracts 68 facial landmarks.
4. Calculates eye and mouth ratios.
5. Detects:
   - Blinking
   - Drowsiness
   - Sleeping
   - Yawning
   - Head Tilt
   - Gaze Direction
6. Plays an alarm and displays a notification when dangerous fatigue is detected.

---

## 📈 Future Improvements

- Email alerts
- SMS notifications
- Mobile application integration
- Driver activity logging
- Cloud dashboard monitoring
- Deep Learning based fatigue prediction

---

## 👨‍💻 Author

Krishna Dhanadia

B.Tech Student | AI & Machine Learning Enthusiast

---

## 📄 License

This project is intended for educational, research, and learning purposes.