# 🚗 AetherEdge Vehicle Counting and Flow Analysis

A production-ready Computer Vision application developed for the **AetherEdge Vehicle Counting Challenge** under the **AetherEdge Student Builders Program**.

The system detects vehicles using **YOLOv8**, tracks them using **ByteTrack**, counts unique vehicle crossings across a configurable virtual line, generates real-time alerts and event logs, produces an annotated output video, and provides an interactive **Streamlit** dashboard.

---

## 📌 Challenge Objective

Build a computer vision system that:

- Detects vehicles in a fixed-camera traffic video
- Tracks each vehicle consistently across frames
- Counts each vehicle only once when crossing a predefined virtual line
- Produces:
  - Total vehicle count
  - Annotated output video
  - Crossing alerts
  - Event logs
- Provides a deployable interface

---

# Features

- YOLOv8 Vehicle Detection
- ByteTrack Multi-Object Tracking
- Virtual Line Crossing Counter
- Duplicate Count Prevention
- Event Logging (CSV)
- Real-time Alert Generation
- Annotated Output Video
- Interactive Streamlit Dashboard
- Configurable Parameters
- Production-style Modular Architecture

---

# Tech Stack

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

# Project Structure

```text
AetherEdge-Vehicle-Counting/
│
├── app.py
├── main.py
├── config.py
├── requirements.txt
├── README.md
│
├── models/
│   └── yolov8n.pt
│
├── configs/
│   └── config.yaml
│
├── datasets/
│   └── video/
│       └── cars.mp4
│
├── outputs/
│   ├── videos/
│   └── logs/
│
├── src/
│   ├── detection/
│   │   └── detector.py
│   │
│   ├── tracking/
│   │   └── tracker.py
│   │
│   ├── counting/
│   │   └── counter.py
│   │
│   ├── reporting/
│   │   ├── alerts.py
│   │   └── logger.py
│   │
│   └── video_processor.py
│
└── assets/
```

---

# System Workflow

```text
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
Vehicle Counter
      │
 ┌────┼─────────────┐
 ▼    ▼             ▼
Alerts CSV Logs Annotated Video
      │
      ▼
Streamlit Dashboard
```

---

# Counting Logic

Each detected vehicle receives a unique **Track ID**.

The system computes the **bottom-center point** of every bounding box and stores its previous position.

A vehicle is counted **only once** when:

- its trajectory intersects the virtual counting line
- the movement matches the configured direction
- the Track ID has not already been counted

This prevents duplicate counting across consecutive frames.

---

# Dashboard Features

The Streamlit dashboard provides:

- Vehicle Count
- Alerts Generated
- Events Logged
- Processing Time
- Annotated Video Preview
- CSV Download
- Annotated Video Download
- Event Table
- Alert Panel

---

# Example Alert

```text
[22.84s] Vehicle crossed line
ID = 14
Class = car
Direction = top_to_bottom
```

---

# Event Log Format

| video_name | timestamp_seconds | event_type | vehicle_class | track_id | direction |
|------------|------------------|------------|---------------|----------|-----------|
| cars.mp4 | 22.84 | line_cross | car | 14 | top_to_bottom |

---



## Installation

Clone the repository:

```bash
git clone https://github.com/akashgadde05/AetherEdge-Vehicle-Counting.git
cd AetherEdge-Vehicle-Counting
```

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

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

# Output

The system generates:

- Annotated MP4 video
- Event Log CSV
- Real-time Alerts
- Vehicle Count Dashboard

Outputs are saved inside:

```text
outputs/
├── videos/
└── logs/
```

---

# Deployment

**Live Streamlit Demo**

https://aetheredge-vehicle-counting.streamlit.app/

---

# Results

Example metrics:

- Total Vehicles Counted: 29
- Event Logs Generated: 29
- Alerts Generated: 29
- Annotated Video Exported Successfully



---

# Author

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
