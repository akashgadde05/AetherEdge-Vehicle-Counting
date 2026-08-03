"""Global Configuration Module for AetherEdge Vehicle Counting & Flow Analysis.

This module centralizes all parameter definitions including paths, model thresholds,
tracking settings, visual rendering properties, and dashboard layouts in an immutable,
type-safe manner using dataclasses and pathlib.
"""

import cv2
import torch
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


def _get_default_model() -> str:
    """Helper function to check for the availability of yolo11n.pt on disk."""
    models_dir = Path(__file__).resolve().parent / "models"
    if (models_dir / "yolo11n.pt").exists() or Path("yolo11n.pt").exists():
        return "yolo11n.pt"
    return "yolov8n.pt"


@dataclass(frozen=True)
class PathConfig:
    """Configures project directory paths and input resources."""

    ROOT_DIR: Path = Path(__file__).resolve().parent
    DATASET_DIR: Path = ROOT_DIR / "datasets"
    INPUT_VIDEO_PATH: Path = DATASET_DIR / "video" / "cars.mp4"
    
    # Target output folders
    OUTPUT_DIR: Path = ROOT_DIR / "output"
    LOGS_DIR: Path = OUTPUT_DIR / "logs"
    VIDEOS_DIR: Path = OUTPUT_DIR / "videos"
    
    # Model storage directory
    MODELS_DIR: Path = ROOT_DIR / "models"


@dataclass(frozen=True)
class ModelConfig:
    """Configures YOLO detection thresholds, target class IDs, and hardware settings."""

    MODEL_NAME: str = field(default_factory=_get_default_model)
    CONFIDENCE_THRESHOLD: float = 0.35
    IOU_THRESHOLD: float = 0.45
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"  # Options: 'cpu', 'cuda', or specific index 'cuda:0'
    
    # Target COCO class indexes to track (2: car, 3: motorcycle, 5: bus, 7: truck)
    VEHICLE_CLASSES: List[int] = field(
        default_factory=lambda: [2]
    )


@dataclass(frozen=True)
class TrackerConfig:
    """Configures the spatial association tracking parameters."""

    MATCH_THRESHOLD: float = 0.8  # Tracker matching threshold (IoU/distance)
    TRACK_BUFFER: int = 30         # Frames to keep lost tracks in memory


@dataclass(frozen=True)
class CountingConfig:
    """Configures the line-crossing metrics and target direction."""

    # Predefined crossing boundary line in the format [(x1, y1), (x2, y2)]
    LINE_COORDINATES: List[Tuple[int, int]] = field(
        default_factory=lambda: [(220, 420), (1080, 420)]
    )
    DIRECTION: str = "top_to_bottom"  # Direction of valid crossing events


@dataclass(frozen=True)
class DrawingConfig:
    """Configures the visualization overlays, colors, and styling."""

    # Colors defined in standard BGR (Blue, Green, Red) format
    LINE_COLOR: Tuple[int, int, int] = (0, 0, 255)         # Solid Red for line
    CROSSED_LINE_COLOR: Tuple[int, int, int] = (0, 255, 0)   # Green flash when crossed
    BOX_COLOR: Tuple[int, int, int] = (255, 255, 0)        # Cyan for vehicle bounding boxes
    TEXT_COLOR: Tuple[int, int, int] = (255, 255, 255)     # White for tags and counts
    BG_COLOR: Tuple[int, int, int] = (0, 0, 0)             # Black for background panels

    FONT_SCALE: float = 0.6
    THICKNESS: int = 2
    FONT_FACE: int = cv2.FONT_HERSHEY_SIMPLEX  # cv2.FONT_HERSHEY_SIMPLEX equivalent text style


@dataclass(frozen=True)
class OutputConfig:
    """Configures targets for exported deliverables."""

    ANNOTATED_VIDEO_NAME: str = "annotated_cars.mp4"
    CSV_LOG_NAME: str = "counting_events.csv"


@dataclass(frozen=True)
class StreamlitConfig:
    """Configures the web metrics dashboard visualization settings."""

    PAGE_TITLE: str = "Vehicle Counting & Flow Analysis Dashboard"
    PAGE_ICON: str = "🚗"
    LAYOUT: str = "wide"
    INITIAL_SIDEBAR_STATE: str = "expanded"
    VIDEO_PREVIEW_WIDTH: int = 700


@dataclass(frozen=True)
class AppConfig:
    """Master Application Configuration wrapper container.
    
    Combines subconfigurations into a single dependency-injectable configuration object.
    """

    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    counting: CountingConfig = field(default_factory=CountingConfig)
    drawing: DrawingConfig = field(default_factory=DrawingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    streamlit: StreamlitConfig = field(default_factory=StreamlitConfig)

    def create_directories(self) -> None:
        """Ensures that all destination folders exist before running processing."""
        self.paths.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.paths.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        self.paths.MODELS_DIR.mkdir(parents=True, exist_ok=True)


# Global configuration instance for application-wide imports
config = AppConfig()
