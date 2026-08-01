"""Vehicle Tracking Module for AetherEdge Vehicle Counting & Flow Analysis.

This module provides the VehicleTracker class, which wraps the Supervision ByteTrack tracker
and associates detections across frames to maintain unique identity trajectories.
"""

import supervision as sv
from loguru import logger

from app_config import AppConfig, config


class VehicleTracker:
    """Wraps the Supervision ByteTrack tracker to associate vehicle detections across video frames.

    Maintains unique tracking identities (IDs) for each vehicle over time.
    """

    def __init__(self, frame_rate: int, app_config: AppConfig = config):
        """Initializes the VehicleTracker.

        Args:
            frame_rate (int): The frame rate of the target video stream, used by ByteTrack.
            app_config (AppConfig): Global configuration instance containing tracking parameters.
        """
        self.config = app_config
        self.frame_rate = frame_rate
        self.tracker = None
        self._initialize_tracker()

    def _initialize_tracker(self) -> None:
        """Instantiates the ByteTrack tracker object.

        Raises:
            RuntimeError: If tracker initialization fails.
        """
        try:
            logger.info(
                f"Initializing ByteTrack with match_thresh={self.config.tracker.MATCH_THRESHOLD}, "
                f"track_buffer={self.config.tracker.TRACK_BUFFER}, frame_rate={self.frame_rate}"
            )
            self.tracker = sv.ByteTrack(
                track_activation_threshold=self.config.model.CONFIDENCE_THRESHOLD,
                lost_track_buffer=self.config.tracker.TRACK_BUFFER,
                minimum_matching_threshold=self.config.tracker.MATCH_THRESHOLD,
                frame_rate=self.frame_rate,
            )
            logger.info("ByteTrack initialized successfully.")
        except Exception as e:
            logger.critical(f"Failed to initialize ByteTrack tracker: {e}")
            raise RuntimeError(f"Tracker initialization failed: {e}") from e

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Associates detections in the current frame with existing trajectories.

        Args:
            detections (sv.Detections): Detections in the current frame.

        Returns:
            sv.Detections: Input detections with tracker IDs assigned.
        """
        if detections is None:
            logger.warning("Received None detections. Returning empty tracked detections.")
            return sv.Detections.empty()

        if self.tracker is None:
            logger.error("ByteTrack tracker is not initialized.")
            return sv.Detections.empty()

        try:
            tracked_detections = self.tracker.update_with_detections(detections)
            return tracked_detections
        except Exception as e:
            logger.error(f"Failed to update tracker with detections: {e}")
            return sv.Detections.empty()
