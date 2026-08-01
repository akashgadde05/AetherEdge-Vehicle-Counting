"""Vehicle Counting Module for AetherEdge Vehicle Counting & Flow Analysis.

This module provides the VehicleCounter class, which evaluates vehicle movements across
a virtual counting line and records single-crossing events.
"""

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np
import supervision as sv
from loguru import logger

from app_config import AppConfig, config


@dataclass(frozen=True)
class CrossingEvent:
    """Represents a unique vehicle line-crossing event.

    Matches the columns expected in the target event log CSV.
    """

    video_name: str
    timestamp_seconds: float
    event_type: str = "line_cross"
    vehicle_class: str = "unknown"
    track_id: int = -1
    direction: str = "top_to_bottom"


class VehicleCounter:
    """Evaluates tracked vehicle positions and counts crossings exactly once."""

    # COCO Class ID mappings for vehicle detections
    CLASS_LABEL_MAP: Dict[int, str] = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }

    def __init__(self, app_config: AppConfig = config):
        """Initializes the VehicleCounter with configuration parameters.

        Args:
            app_config (AppConfig): Configuration object containing counting line definitions and directions.
        """
        self.config = app_config
        self.total_count: int = 0
        
        # Core counting parameters extracted from configuration
        line_coords = self.config.counting.LINE_COORDINATES
        (x1, y1), (x2, y2) = line_coords
        self.line_x_start: int = min(x1, x2)
        self.line_x_end: int = max(x1, x2)
        self.line_y: int = y1
        self.target_direction: str = self.config.counting.DIRECTION

        # State tracking sets and dictionaries
        self.counted_ids: Set[int] = set()
        self.track_history: Dict[int, Tuple[int, int]] = {}
        self.last_seen: Dict[int, int] = {}
        self.frame_count: int = 0

        logger.info(
            f"Initialized VehicleCounter with virtual line y={self.line_y} "
            f"from x={self.line_x_start} to x={self.line_x_end}, direction={self.target_direction}"
        )

    def _calculate_bottom_center(self, bbox: np.ndarray) -> Tuple[int, int]:
        """Calculates the bottom-center coordinate of a vehicle bounding box.

        This serves as the contact reference point on the road surface.

        Args:
            bbox (np.ndarray): Bounding box in [x1, y1, x2, y2] format.

        Returns:
            Tuple[int, int]: (x, y) coordinates of the bottom-center point.
        """
        x1, y1, x2, y2 = bbox
        x_center = int((x1 + x2) / 2)
        y_bottom = int(y2)
        return (x_center, y_bottom)

    def _detect_crossing(self, prev_pos: Tuple[int, int], curr_pos: Tuple[int, int]) -> bool:
        """Evaluates if the vector from prev_pos to curr_pos intersects the counting line segment.

        Args:
            prev_pos (Tuple[int, int]): Bounding box bottom-center at frame t-1.
            curr_pos (Tuple[int, int]): Bounding box bottom-center at frame t.

        Returns:
            bool: True if a crossing occurred matching the target direction within the line boundaries.
        """
        x_prev, y_prev = prev_pos
        x_curr, y_curr = curr_pos

        # Prevent division by zero
        if y_curr == y_prev:
            return False

        # Interpolate the x position where the trajectory intersects the line y
        x_cross = x_prev + (x_curr - x_prev) * ((self.line_y - y_prev) / (y_curr - y_prev))
        
        # Confirm the intersection point lies on the line segment
        if not (self.line_x_start <= x_cross <= self.line_x_end):
            return False

        # Validate based on configured direction
        if self.target_direction == "top_to_bottom":
            return y_prev <= self.line_y and y_curr > self.line_y
        elif self.target_direction == "bottom_to_top":
            return y_prev >= self.line_y and y_curr < self.line_y

        return False

    def update(self, tracked_detections: sv.Detections, timestamp: float = 0.0) -> Tuple[int, List[CrossingEvent]]:
        """Processes tracked detections, updates counting state, and returns crossing events.

        Args:
            tracked_detections (sv.Detections): Active tracks containing bounding boxes and track IDs.
            timestamp (float): The current elapsed video time in seconds. Defaults to 0.0.

        Returns:
            Tuple[int, List[CrossingEvent]]: Cumulative vehicle count and events generated in this frame.
        """
        crossing_events: List[CrossingEvent] = []
        self.frame_count += 1

        # 1. Handle empty tracked detections
        if tracked_detections is None or len(tracked_detections) == 0:
            return self.total_count, crossing_events

        # 2. Verify that tracker IDs exist
        if tracked_detections.tracker_id is None:
            logger.warning("No tracker IDs found in detections. Ensure tracker runs before counter.")
            return self.total_count, crossing_events

        # 3. Track active IDs in current frame to prune old history later
        # Iterate over detections in current frame
        for i in range(len(tracked_detections)):
            # Safely extract track ID and check for None or NaN values safely
            raw_track_id = tracked_detections.tracker_id[i]
            if raw_track_id is None:
                continue
            if isinstance(raw_track_id, (float, np.floating)) and np.isnan(raw_track_id):
                continue
            
            track_id = int(raw_track_id)
            self.last_seen[track_id] = self.frame_count

            # Extract bounding box and class ID safely
            bbox = tracked_detections.xyxy[i]
            
            raw_class_id = (
                tracked_detections.class_id[i]
                if tracked_detections.class_id is not None
                else None
            )
            
            if raw_class_id is None or (
                isinstance(raw_class_id, (float, np.floating)) and np.isnan(raw_class_id)
            ):
                class_id = -1
            else:
                class_id = int(raw_class_id)
            
            # Compute current reference position
            curr_pos = self._calculate_bottom_center(bbox)
            
            # Retrieve previous position of this object
            prev_pos = self.track_history.get(track_id)

            # Store current position in history for the next frame
            self.track_history[track_id] = curr_pos

            # If no historical coordinate exists, we cannot determine crossing yet
            if prev_pos is None:
                continue

            # Skip calculation if the object has already been counted
            if track_id in self.counted_ids:
                continue

            # Evaluate crossing geometry
            if self._detect_crossing(prev_pos, curr_pos):
                self.counted_ids.add(track_id)
                self.total_count += 1

                # Map class ID to text label (fallback to unknown)
                class_label = self.CLASS_LABEL_MAP.get(class_id, "unknown")
                video_name = self.config.paths.INPUT_VIDEO_PATH.name

                event = CrossingEvent(
                    video_name=video_name,
                    timestamp_seconds=round(timestamp, 2),
                    vehicle_class=class_label,
                    track_id=track_id,
                    direction=self.target_direction
                )
                crossing_events.append(event)
                logger.info(
                    f"Vehicle crossed line! Track ID: {track_id}, Class: {class_label}, "
                    f"Time: {event.timestamp_seconds}s. Total count: {self.total_count}"
                )

        # 4. Prune historical coordinates of tracks that have been inactive
        # for longer than the TRACK_BUFFER frames to prevent memory leaks.
        buffer_limit = self.config.tracker.TRACK_BUFFER
        for tid in list(self.track_history.keys()):
            if self.frame_count - self.last_seen.get(tid, 0) > buffer_limit:
                self.track_history.pop(tid, None)
                self.last_seen.pop(tid, None)

        return self.total_count, crossing_events
