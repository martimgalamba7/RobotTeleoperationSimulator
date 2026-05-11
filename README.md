# Robot Teleoperation Simulator & Digital Twin

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![Build](https://img.shields.io/badge/platform-macOS%20|%20Windows-lightgrey.svg)

This project is an advanced **Robot Teleoperation Simulator and Digital Twin**, designed to allow real-time control of a robotic avatar through motion capture (Pose Estimation). The system uses computer vision to map human kinematics onto a 2.5D robotic model with integrated movement physics and safety systems.

---

## 🚀 Key Features

- **Real-Time Motion Capture:** Powered by MediaPipe for precise detection of 33 human body landmarks.
- **High-Fidelity 2.5D Rendering:** A perspective projection system that converts 3D coordinates to a 2D screen without the need for heavy engines (like OpenGL or Unity).
- **Dynamic Locomotion:** The robot walks or runs based on your actual knee lift cadence (Gait Analysis).
- **Lean-to-Steer Control:** The robot detects body leans to move forward, backward, left, or right.
- **"X-Stop" Safety Mechanism:** An "X" gesture with arms across the chest triggers an immediate emergency stop (simulating torque loss/gravity effects).
- **Smoothing Filters:** Implementation of the *One Euro Filter* to eliminate camera jitter and ensure fluid movements.
- **Auto-Calibration:** The system automatically adjusts to the user's height and arm span within the first few seconds of use.

---

## 📸 Camera & Device Support

The simulator is designed for versatile image capture across different platforms:

### 🍏 macOS & iOS (Native)
Optimized for the Apple ecosystem. Uses **Continuity Camera** to allow you to use your iPhone as a high-quality wireless camera.
- **Index 0:** Built-in Mac Camera.
- **Index 1:** iPhone (via Continuity Camera).

### 🪟 Windows
The program is **100% compatible with Windows**. All libraries (Pygame, OpenCV, MediaPipe) work identically. On Windows, the program will detect connected USB webcams as indices 0 and 1.

### 🤖 Android (Via Integration)
To use an Android smartphone as a camera on Windows or Mac:
1. Install a virtual webcam app (e.g., **DroidCam** or **Iriun Webcam**).
2. Connect the Android device to the PC via USB or Wi-Fi.
3. The simulator will detect the Android device as a standard video input.

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.9 or higher.
- A webcam (built-in or external).

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/RobotTeleoperationSimulator.git
cd RobotTeleoperationSimulator
```

### 2. Create a Virtual Environment (Recommended)
**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```
**Windows:**
```bash
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🎮 How to Use

Run the main file:
```bash
python main.py
```

### Keyboard Controls
| Key | Action |
| :--- | :--- |
| `0` | Switch to Primary Camera (Mac/Webcam 0) |
| `1` | Switch to Secondary Camera (iPhone/Webcam 1) |
| `R` | Reset System (after an emergency stop) |
| `ESC` | Exit Program |

### Control Gestures
- **Move:** Lift your knees alternately (marching in place).
- **Run:** Increase the speed of your marching cadence.
- **Direction:** Lean your torso sideways or forward/backward.
- **Emergency:** Cross your arms in an "X" shape in front of your chest for 1 second to power down the robot's motors.

---

## 📊 Telemetry (HUD)

The simulator display provides real-time data:
- **Status:** IDLE, OPERATING, MOVING, or CRITICAL STOP.
- **Joint Angles:** Exact angles for elbows, shoulders, and knees.
- **Velocity:** Current speed in m/s.
- **X-Stop Arming:** A progress bar indicating the activation of the emergency gesture.

---

## ⚖️ License

This project is licensed under the [MIT License](LICENSE).

---

## 👨‍💻 Author

Developed by **Martim Galamba**.
Project developed for the AGR-TC course unit (3rd Year).
Supervision: Prof. Carla.
