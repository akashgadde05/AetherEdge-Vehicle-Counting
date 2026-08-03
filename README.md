# 🚗 Vehicle Counting and Flow Analysis System

A computer vision system for detecting, tracking, and counting vehicles in traffic videos. This project was developed as a submission for the AetherEdge Vehicle Counting Challenge under the AetherEdge Student Builders Program.

The system detects vehicles using **YOLOv8**, tracks them using **ByteTrack**, counts unique vehicle crossings across a configurable virtual line, generates real-time alerts and event logs, produces an annotated output video, and provides an interactive **Streamlit** dashboard.

---

## 📌 Challenge Objective

Build a computer vision system that:

- Detects vehicles in a fixed-camera traffic video
- Tracks each vehicle consistently across frames
- Counts each vehicle only once when crossing a predefined virtual line
- Produces:
  - Total vehicle crossing count
  - Annotated output video
  - Crossing alerts
  - Event logs
- Provides a deployable interface

---

## ✨ Features

- YOLOv8 vehicle detection
- ByteTrack multi-object tracking
- Virtual line crossing counter
- Duplicate count prevention
- Event logging (CSV)
- Real-time alert generation
- Annotated output video
- Interactive Streamlit dashboard
- Configurable parameters
- Production-style modular architecture

---

## 📁 Repository Highlights

- **Modular Python architecture** – Clean separation of detection, tracking, counting, and reporting modules
- **YOLOv8 detection** – State-of-the-art object detection model for vehicle identification
- **ByteTrack tracking** – Robust multi-object tracking with occlusion handling
- **Streamlit deployment** – Interactive web dashboard for visualization and analysis
- **CSV event logging** – Comprehensive logging of all crossing events
- **Configurable pipeline** – YAML-based configuration for easy parameter tuning
- **CPU-compatible inference** – Optimized to run on systems without dedicated GPU

---

## 🛠️ Technology Stack

| Category | Technology |
|----------|------------|
| Language | Python 3.11+ |
| Detection | YOLOv8 (Ultralytics) |
| Tracking | ByteTrack |
| Computer Vision | OpenCV |
| Detection Wrapper | Supervision |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Logging | Loguru |
| Configuration | YAML |

---

## 📂 Project Structure

```text
AetherEdge-Vehicle-Counting/
│
├── app.py                      # Streamlit dashboard application
├── main.py                     # Main processing pipeline
├── config.py                   # Configuration loader
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── runtime.txt                 # Python runtime specification
│
├── models/
│   └── yolov8n.pt              # YOLOv8 nano weights
│
├── configs/
│   └── config.yaml             # Pipeline configuration
│
├── datasets/
│   └── video/
│       └── cars.mp4            # Input traffic video
│
├── outputs/
│   ├── videos/                 # Annotated output videos
│   └── logs/                   # Event log files
│
├── src/
│   ├── detection/
│   │   └── detector.py         # YOLOv8 detection wrapper
│   │
│   ├── tracking/
│   │   └── tracker.py          # ByteTrack integration
│   │
│   ├── counting/
│   │   └── counter.py          # Line crossing logic
│   │
│   ├── reporting/
│   │   ├── alerts.py           # Alert generation
│   │   └── logger.py           # CSV logging
│   │
│   └── video_processor.py      # Video processing pipeline
│
└── assets/                     # Additional assets


🔄 System Workflow
text
Input Video
      │
      ▼
YOLOv8 Vehicle Detection
      │
      ▼
ByteTrack Tracking
      │
      ▼
Virtual Line Crossing Logic
      │
      ▼
Vehicle Crossing Counter
      │
 ┌────┼─────────────┐
 ▼    ▼             ▼
Alerts CSV Logs Annotated Video
      │
      ▼
Streamlit Dashboard
🧮 Counting Logic
Each detected vehicle receives a unique Track ID from ByteTrack.

The system computes the bottom-center point of every bounding box and stores its previous position across frames.

A vehicle crossing is counted only once when:

Its trajectory intersects the virtual counting line

The movement matches the configured direction

The Track ID has not already been counted

This approach prevents duplicate counting across consecutive frames and ensures accurate vehicle flow measurement.

📊 Dashboard Features
The Streamlit dashboard provides:

Vehicle Crossing Count – Total unique vehicles counted

Alerts Generated – Number of crossing alerts triggered

Events Logged – Total events recorded in CSV

Processing Time – Video processing duration

Annotated Video Preview – Side-by-side comparison

CSV Download – Export event logs

Annotated Video Download – Download processed video

Event Table – Detailed event listings

Alert Panel – Real-time alert display

🔔 Example Alert
text
[22.84s] Vehicle crossed line
ID = 14
Class = car
Direction = top_to_bottom
📝 Event Log Format
video_name	timestamp_seconds	event_type	vehicle_class	track_id	direction
cars.mp4	22.84	line_cross	car	14	top_to_bottom
🔧 Installation
Clone the repository:

<<<<<<< HEAD
---

# Event Log Format

| video_name | timestamp_seconds | event_type | vehicle_class | track_id | direction |
|------------|------------------|------------|---------------|----------|-----------|
| cars.mp4 | 22.84 | line_cross | car | 14 | top_to_bottom |

---



## Installation

Clone the repository:

```bash
=======
bash
>>>>>>> d5d85b3 (Update)
git clone https://github.com/akashgadde05/AetherEdge-Vehicle-Counting.git
cd AetherEdge-Vehicle-Counting
Create and activate a virtual environment (recommended):

<<<<<<< HEAD
Create a virtual environment (recommended):

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux/macOS**
```bash
source venv/bin/activate
```

Install dependencies:
=======
Linux/macOS:
>>>>>>> d5d85b3 (Update)

bash
python3 -m venv venv
source venv/bin/activate
Windows:

bash
python -m venv venv
venv\Scripts\activate
Install dependencies:

bash
pip install -r requirements.txt
▶️ Running the Application
Ensure your virtual environment is activated, then launch the Streamlit dashboard:

<<<<<<< HEAD
Run the application:

```bash
=======
bash
>>>>>>> d5d85b3 (Update)
streamlit run app.py
The dashboard will open in your default web browser at http://localhost:8501.

📤 Outputs
The system generates:

Annotated MP4 video – Visualized with bounding boxes and crossing indicators

Event Log CSV – Comprehensive record of all crossing events

Real-time Alerts – Console and dashboard alerts for each crossing

Vehicle Crossing Dashboard – Interactive metrics and visualizations

Outputs are saved inside:

text
outputs/
├── videos/    # Annotated videos
└── logs/      # CSV event logs
🌐 Deployment
Live Streamlit Demo

https://aetheredge-vehicle-counting.streamlit.app/

📊 Sample Results
Total Vehicle Crossings Counted: 29

Event Logs Generated: 29

Alerts Generated: 29

Annotated Output Video Successfully Generated

👤 Author
Akash Gadde

GitHub: https://github.com/akashgadde05

LinkedIn: https://www.linkedin.com/in/akash-gadde/

🙏 Acknowledgements
This project was developed as part of the AetherEdge Vehicle Counting Challenge under the AetherEdge Student Builders Program.

Built with:

Ultralytics YOLOv8

ByteTrack

OpenCV

Supervision

Streamlit

📄 License
This repository is provided for educational and demonstration purposes. The code is made available for learning and portfolio use.

Important: The challenge dataset belongs to the challenge organizers and should not be redistributed. Please use the dataset only as part of this challenge and for educational purposes.

⭐ If you found this project useful or interesting, consider giving the repository a star.

text

---

This is the complete README.md file. Simply copy all the content above and paste it into your `README.md` file. The formatting will render correctly on GitHub with proper Markdown support, including:

<<<<<<< HEAD
**Akash Gadde**

GitHub

https://github.com/akashgadde05

LinkedIn

https://www.linkedin.com/in/akash-gadde/

---

# Acknowledgements

This project was developed as part of the **AetherEdge Vehicle Counting Challenge** under the **AetherEdge Student Builders Program**.

Built using:

- Ultralytics YOLOv8
- ByteTrack
- OpenCV
- Supervision
- Streamlit

---

# License

This project is intended for educational purposes as part of the AetherEdge Student Builders Challenge.

The challenge dataset is provided for challenge use only and should not be redistributed.
=======
- Emojis for major section headings
- Proper code blocks with language specifications
- Formatted tables
- Tree structure for project organization
- All links preserved
- Virtual environment creation and activation steps included
>>>>>>> d5d85b3 (Update)
