# AetherEdge Vehicle Counting and Flow Analysis System
## System Architecture & Technical Design Document

This document details the system design, software architecture, data flow, and development blueprint for the production-grade **Vehicle Counting and Flow Analysis** system developed for the AetherEdge Student Builders Challenge.

---

## 1. Directory Structure

A clean, modular, and standard pythonic project structure to separate concern areas: Core ML pipeline, Dashboard UI, Configs, Logs, and Verification Tests.

```text
vehicle-counter/
│
├── .gitignore                      # Standard Python Git ignore patterns
├── README.md                       # System architecture, design blueprint, and usage guide (this file)
├── requirements.txt                # Fixed list of python package dependencies
├── config.py                       # Global settings (line coordinates, thresholds, paths, class IDs)
├── main.py                         # CLI entry point to run processing on video files (kept minimal)
├── app.py                          # Streamlit UI dashboard entry point
│
├── src/                            # Main source code directory
│   ├── __init__.py
│   ├── video_processor.py          # Coordinates pipeline execution: Read -> Detect -> Track -> Count -> Log -> Draw -> Save
│   │
│   ├── detection/                  # Deep learning inference wrappers
│   │   ├── __init__.py
│   │   ├── detector.py             # YOLO detector module (handles inference, confidence filter)
│   │   └── classes.py              # Class ID mapping (COCO class filters for vehicles)
│   │
│   ├── tracking/                   # Spatial temporal association & tracking
│   │   ├── __init__.py
│   │   └── tracker.py              # ByteTrack / BoT-SORT integration
│   │
│   ├── counting/                   # Dedicated counting logic (Separate responsibility)
│   │   ├── __init__.py
│   │   └── counter.py              # Geometric intersection math & line crossing event emitter
│   │
│   ├── reporting/                  # Logging and notifications
│   │   ├── __init__.py
│   │   ├── logger.py               # Serializes events to CSV matching sample schema
│   │   └── alerter.py              # Analyzes traffic density & fires alerts (toast, console, webhook)
│   │
│   └── utils/                      # Helper modules
│       ├── __init__.py
│       ├── drawing.py              # Frame drawing utilities (bounding boxes, labels, trace overlays)
│       ├── time_utils.py           # Video frame indices to timestamp conversion helpers
│       ├── geometry.py             # Segment intersection and coordinate math helpers
│       └── video_utils.py          # Video metadata query tools and codec configurations
│
├── datasets/                       # Challenge inputs (provided read-only)
│   ├── video/
│   │   └── cars.mp4                # 60s, 50fps, 1280x720 vehicle video
│   ├── line_definitions.json       # Predefined counting line: [[220, 420], [1080, 420]]
│   ├── dataset_manifest.csv        # Metadata mapping video properties
│   ├── challenge_brief.md          # Challenge instructions and guidelines
│   └── sample_output_format.csv    # Event CSV schema
│
├── output/                         # Directory for generated files
│   ├── logs/                       # Generated event logs (CSV format)
│   └── videos/                     # Annotated output videos with overlay graphics
│
└── tests/                          # Automated testing directory
    ├── __init__.py
    ├── test_counter.py             # Unit tests for line crossing math (normal/diagonal/edge cases)
    └── test_detector.py            # Unit tests verifying mock input detections
```

---

## 2. Software Architecture

The system follows a **Modular Layered Architecture** pattern, separating presentation, orchestration, core processing engines, and analytics.

```mermaid
graph TD
    subgraph Presentation Layer
        UI[Streamlit UI - app.py]
        CLI[CLI Entrypoint - main.py]
    end

    subgraph Orchestration Layer
        VP[Video Processor - src/video_processor.py]
    end

    subgraph Core CV Layer
        DET[Vehicle Detector - src/detection/detector.py]
        TRK[Vehicle Tracker - src/tracking/tracker.py]
        CNT[Crossing Counter - src/counting/counter.py]
    end

    subgraph Data & Logging Layer
        LOG[Event Logger - src/reporting/logger.py]
        ALT[Alerter - src/reporting/alerter.py]
        CONF[Config Module - config.py]
        UTL[Utility Package - src/utils/]
    end

    %% Flow connections
    UI --> VP
    CLI --> VP
    VP --> DET
    VP --> TRK
    VP --> CNT
    CNT --> LOG
    CNT --> ALT
    VP -.-> UTL
    CONF -.-> DET
    CONF -.-> CNT
```

---

## 3. Data Flow

The frame-by-frame data flow moves through a strictly sequential processing pipeline managed by the `VideoProcessor` coordinator:

```mermaid
sequenceDiagram
    autonumber
    participant V as Video Source / File
    participant P as Video Processor (src/video_processor.py)
    participant D as Detector (YOLO)
    participant T as Tracker (ByteTrack)
    participant C as Crossing Counter
    participant L as Event Logger
    participant F as Annotated Frame Writer

    loop For each Frame in Video
        V->>P: Read raw image frame (numpy array)
        P->>D: Forward raw frame
        D->>D: Detect objects & filter by threshold & class IDs
        D->>P: Return bounding boxes (xyxy), confidence scores, and class labels
        P->>T: Forward filtered detections
        T->>T: Associate boxes with existing trajectories (Kalman Filter + IoU match)
        T->>P: Return tracked bounding boxes with persistent Track IDs
        P->>C: Pass frame index, timestamp, and active tracks
        C->>C: Compute vehicle bottom-center point
        C->>C: Run Line Crossing Segment Intersection Math
        alt Line Crossed & Direction = top_to_bottom & Track ID not yet counted
            C->>C: Increment counter & update track state to 'crossed'
            C->>L: Emit raw event details
            L->>L: Buffer event (Timestamp, ID, Class, Direction)
        end
        C->>P: Return updated counts, event list, and trajectory history
        P->>P: Call src/utils/drawing.py to overlay boxes, lines & count statistics
        P->>F: Save annotated frame to output video file
    end
    P->>L: Finalize event collection
    L->>L: Write event logs to output CSV file
```

---

## 4. Detailed Module Responsibilities

### 4.1 Orchestration Module (`src/video_processor.py`)
*   `VideoProcessor`:
    *   **Goal**: Keep `main.py` and `app.py` minimal by acting as the central engine coordinator.
    *   **Responsibilities**:
        1. **Initialize CV Components**: Instantiates detector, tracker, and counter objects.
        2. **Read Frame**: Controls standard video reading routines and formats inputs.
        3. **Process Pipeline**: Passes data in sequence (`Detect -> Track -> Count -> Log`).
        4. **Draw Overlay**: Interacts with `src/utils/drawing.py` to paint current annotations.
        5. **Save Frame**: Commits drawn frame matrix to output stream.

### 4.2 Core Computer Vision Modules
*   `src/detection/detector.py`:
    *   `VehicleDetector`: Wrapper around deep learning libraries (e.g. YOLOv8). Filters predictions down to targeted vehicle labels based on configured settings.
*   `src/tracking/tracker.py`:
    *   `VehicleTracker`: Connects multi-object association framework (e.g. ByteTrack). Handles bounding box matching to persistent frames.
*   `src/counting/counter.py`:
    *   `CrossingCounter`: Maintains history positions of tracked items.
    *   *Mathematical Line Crossing Logic:*
        *   **Reference Point**: Use the bottom center of the bounding box $(x_c, y_c) = (\frac{x_1 + x_2}{2}, y_2)$ as it represents the vehicle's contact point on the road surface, minimizing perspective distortions.
        *   **Intersection Formula**:
            *   Let the virtual line segment be defined by points $P_1 = (220, 420)$ and $P_2 = (1080, 420)$.
            *   For active track $k$, let its position at frame $t-1$ be $A = (x_{t-1}, y_{t-1})$ and at frame $t$ be $B = (x_t, y_t)$.
            *   A crossing occurs if segment $\overline{AB}$ intersects segment $\overline{P_1P_2}$.
            *   Since the line is perfectly horizontal ($y_{cross} = 420$), a crossing from `top_to_bottom` requires:
                $$y_{t-1} \le 420 \quad \text{and} \quad y_t > 420$$
            *   The intersection x-coordinate $x_{cross}$ is calculated as:
                $$x_{cross} = x_{t-1} + (x_t - x_{t-1}) \cdot \left( \frac{420 - y_{t-1}}{y_t - y_{t-1}} \right)$$
            *   The crossing is valid if the intersection occurs within the line boundaries:
                $$220 \le x_{cross} \le 1080$$
        *   **Duplicate Elimination**: Maintains a set `counted_track_ids` of track IDs that have successfully crossed the line. If `track_id` is already in the set, it is ignored, ensuring each vehicle is counted **exactly once** even if tracking noise causes it to hover or jitter over the line.

### 4.3 Support & Utilities Modules (`src/utils/`)
*   `src/utils/drawing.py`:
    *   Houses drawing primitives using OpenCV.
    *   Functions: `draw_boxes_and_labels()`, `draw_counting_line()`, `draw_trajectories()`, `draw_dashboard_overlay()`.
*   `src/utils/time_utils.py`:
    *   Handles frame-rate-aware conversions.
    *   Functions: `frame_to_timestamp(frame_idx, fps)` and formats timings.
*   `src/utils/geometry.py`:
    *   Performs core segment intersection calculations independent of the counter class.
    *   Functions: `check_segment_intersection(line_a, line_b)` and coordinates mapping.
*   `src/utils/video_utils.py`:
    *   Controls file-handling, metadata extraction, validation of sizes, and FPS constraints.

### 4.4 Reporting & Analytics Module (`src/reporting/`)
*   `EventLogger`: Buffers events and dumps CSV records.
*   `AlertManager`: Triggers and processes density limits.

---

## 5. Development Roadmap (7-Day Plan)

```
┌────────────────────────────────────────────────────────┐
│  Day 1: Environment Setup & Data Examination           │
├────────────────────────────────────────────────────────┤
│  Day 2: Detector and Tracker Core Integration         │
├────────────────────────────────────────────────────────┤
│  Day 3: Implementation of Dedicated Counting Package  │
├────────────────────────────────────────────────────────┤
│  Day 4: Logging Architecture, Alerts & Utils Library   │
├────────────────────────────────────────────────────────┤
│  Day 5: Streamlit Web Dashboard Development            │
├────────────────────────────────────────────────────────┤
│  Day 6: Hyperparameter Optimization and System Testing │
├────────────────────────────────────────────────────────┤
│  Day 7: Performance Evaluation & Final Deliverables    │
└────────────────────────────────────────────────┘
```

*   **Day 1: Setup & Initialization**
    *   Initialize the repository, directory folders, and environment setup (`requirements.txt`).
    *   Load and parse `line_definitions.json` and verify the video stream metadata.
*   **Day 2: Object Detection & Tracking**
    *   Integrate `ultralytics` YOLO model inference.
    *   Configure ByteTrack tracker and build frame processing visual overlay showing IDs.
*   **Day 3: Dedicated Counting Module**
    *   Implement line-crossing intersection mathematics in `src/counting/counter.py` utilizing utility modules.
    *   Create internal historical trajectory queue buffers for each active tracker ID.
    *   Build tests evaluating crossing events from synthetic coordinates.
*   **Day 4: Logging, Utilities & Alerts**
    *   Create CSV event output logger mapping to the requested schema.
    *   Build utilities for time conversion, drawing, geometry checks.
    *   Develop threshold alert triggers for high vehicle frequency or abnormal classes.
*   **Day 5: Streamlit Application**
    *   Build the user interface: sidebar parameters (threshold sliders, line customization overlays).
    *   Support dynamic media playing, metrics boards, and download links for results.
*   **Day 6: Optimization & Edge Cases**
    *   Tune confidence, IoU, and tracking frame-buffer limits to minimize ID switches.
    *   Perform code cleanups, lint checks, and run end-to-end integration tests.
*   **Day 7: Documentation & Deliverables Packaging**
    *   Produce the final processed video and logs.
    *   Prepare the final evaluation package and draft the technical submission report.

---

## 6. Risks & Practical Mitigations

| Risk | Impact | Technical Mitigation Strategy |
| :--- | :--- | :--- |
| **Track ID Switching** (Occurs when objects overlap or get occluded, causing duplicate counts when the same car gets a new ID). | High | 1. Implement ByteTrack tracker which leverages low-confidence detections to preserve track state during partial occlusion.<br>2. Set tracker maximum age parameter (`max_age`) high enough (e.g., 30-50 frames at 50fps) to handle temporary visual obstructions. |
| **Perspective Projection Shift** (Bounding box size and position change dynamically as cars move close to the camera). | Medium | Anchor the tracking trajectory checking point to the **bottom-center** of the bounding box. The bottom-center maintains a consistent spatial relation with the 2D ground plane (road), whereas the bounding box centroid fluctuates vertically due to height and scale changes. |
| **FPS Bottlenecks / High CPU Latency** (A video of 50 FPS requires fast frame processing to run smoothly). | High | 1. Utilize the lightweight `yolov8n` (nano) or `yolov8s` (small) variants, which deliver high inference speed while maintaining robust vehicle detection accuracy.<br>2. Implement resolution downscaling during the inference step (e.g., processing at `640x360` instead of `1280x720`) while scaling the bounding box coords back to full resolution for exact intersection math. |
| **Line Jitter and Multi-Crossings** (Vehicles stopping on the line or moving slowly, causing coordinates to jitter back and forth). | Medium | Once a unique track ID registers a crossing event, tag its state as `crossed = True` inside a persistent memory dictionary. Ignore subsequent boundary line crossings from the same tracking ID. |

---

## 7. Development & Engineering Best Practices

1.  **Configuration Decoupling**: Keep all core configurations (line coordinates, video paths, thresholds, model sizes) inside [config.py](file:///c:/Users/akash/Downloads/vehicle-counter/config.py). Never hardcode these values directly in the pipeline code.
2.  **State Isolation**: Keep detector, tracker, and counter modules state-free where possible, or encapsulate states cleanly inside separate class instances. This makes code testable and facilitates multi-stream scaling in the future.
3.  **Strict Linting & Typing**: Use static type hints (`typing` module) across all core module interfaces to prevent runtime data-type mismatches (e.g., coordinates as float vs. integers).
4.  **Unit Testing Framework**: Write test fixtures in `tests/` to run intersection math with mock trajectories (e.g., moving top-to-bottom, bottom-to-top, diagonally, or stalling completely on the line) to guarantee the counting math is 100% correct before running the ML model.
5.  **UI Performance**: In Streamlit, avoid rendering the raw video frame-by-frame if it degrades frame rates. Instead, run processing in the background, save the output video, and display the metrics dashboard alongside a playable processed video output.
