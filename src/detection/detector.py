"""Vehicle Detection Module for AetherEdge Vehicle Counting & Flow Analysis.

This module provides the VehicleDetector class, which wraps the Ultralytics YOLO model
and performs frame-level vehicle detection, filtering by configured class IDs and threshold bounds.
Detections are exported in a Supervision-compatible format.
"""

from pathlib import Path

import numpy as np
import supervision as sv
from loguru import logger
from ultralytics import YOLO

from app_config import AppConfig, config


class VehicleDetector:
    """Wraps Ultralytics YOLO inference to detect vehicles in BGR video frames.

    Provides stable configurations for detection classes, confidence, and IoU thresholds,
    returning supervision.Detections objects.
    """

    def __init__(self, app_config: AppConfig = config):
        """Initializes the VehicleDetector with the provided configuration.

        Args:
            app_config (AppConfig): Configuration object containing paths, model, and threshold configurations.
        """
        self.config = app_config
        self.model: YOLO | None = None
        self._initialize_model()

    def _initialize_model(self) -> None:
        """Loads the YOLO model weights into memory only once.

        Allows automated download of pretrained weights from Ultralytics repos if
        the file is missing from local models directory.

        Raises:
            FileNotFoundError: If the model file is invalid or cannot be initialized.
        """
        model_name: str = self.config.model.MODEL_NAME
        model_path: Path = self.config.paths.MODELS_DIR / model_name
        
        # Ensure the directory structure exists before model initialization
        self.config.create_directories()

        try:
            if model_path.exists():
                logger.info(
                    f"Loading model: {model_name} from local path "
                    f"{model_path} on device: {self.config.model.DEVICE}"
                )
                self.model = YOLO(str(model_path))
            else:
                logger.warning(
                    f"Local model not found at {model_path}. "
                    f"Loading/downloading pretrained model '{model_name}' automatically."
                )
                self.model = YOLO(model_name)
                
        except Exception as e:
            logger.critical(
                f"Failed to load YOLO model. Error details: {e}"
            )
            raise FileNotFoundError(
                f"YOLO model weights could not be loaded: {e}"
            ) from e

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Performs forward inference on a single BGR OpenCV frame image.

        Args:
            frame (np.ndarray): Input OpenCV frame in BGR format.

        Returns:
            sv.Detections: Supervision-compatible detections class containing bounding boxes,
                           confidence scores, and class labels.
        """
        # 1. Validate the input frame is a non-empty 3-channel BGR image
        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            logger.warning("Received invalid or empty BGR frame for detection. Returning empty detections.")
            return sv.Detections.empty()

        # 2. Check if model is initialized
        if self.model is None:
            logger.error("YOLO model is not initialized. Run _initialize_model first.")
            return sv.Detections.empty()

        # 3. Perform YOLO inference inside a safe transaction block
        try:
            # We filter classes directly in YOLO's predict step to optimize internal performance
            results = self.model.predict(
                source=frame,
                conf=self.config.model.CONFIDENCE_THRESHOLD,
                iou=self.config.model.IOU_THRESHOLD,
                device=self.config.model.DEVICE,
                classes=self.config.model.VEHICLE_CLASSES,
                verbose=False
            )

            if not results:
                logger.debug("YOLO inference returned no results.")
                return sv.Detections.empty()

            # 4. Convert Ultralytics output to Supervision format
            detections = sv.Detections.from_ultralytics(results[0])
            return detections

        except Exception as e:
            logger.error(f"Inference failure encountered during frame processing: {e}")
            return sv.Detections.empty()
