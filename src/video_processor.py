"""Video Processing Pipeline Orchestrator for AetherEdge Vehicle Counting.

This module provides the VideoProcessor class, which coordinates frame reading,
vehicle detection, tracking, crossing counters, frame rendering, and saving files.
"""

import time
from typing import Dict

import cv2
import numpy as np
import supervision as sv
from loguru import logger

from app_config import AppConfig, config
from src.counting.counter import CrossingEvent, VehicleCounter
from src.detection.detector import VehicleDetector
from src.tracking.tracker import VehicleTracker

# Immutable vehicle class mapping for visualization labels
VEHICLE_CLASS_MAP: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


class VideoProcessor:
    """Orchestrates the sequential frame pipeline (Read -> Detect -> Track -> Count -> Draw -> Save)."""

    def __init__(self, app_config: AppConfig = config):
        """Initializes the VideoProcessor and core sub-engines.

        Args:
            app_config (AppConfig): Configuration object containing paths, thresholds, and dimensions.
        """
        self.config = app_config
        self.detector = VehicleDetector(app_config=self.config)
        self.counter = VehicleCounter(app_config=self.config)
        self.tracker = None  # Tracker is instantiated dynamically in process_video using actual FPS
        self.line_flash_frames = 0  # Green flash counter for crossing events

    def _draw_line(self, frame: np.ndarray) -> None:
        """Draws the virtual counting line segment on the video frame.

        Args:
            frame (np.ndarray): The current frame matrix.
        """
        line_coords = self.config.counting.LINE_COORDINATES
        p1 = tuple(line_coords[0])
        p2 = tuple(line_coords[1])

        # Green flash for 3 frames after a crossing event, then red
        if self.line_flash_frames > 0:
            color = (0, 255, 0)  # Green
        else:
            color = self.config.drawing.LINE_COLOR  # Red

        cv2.line(
            frame,
            p1,
            p2,
            color,
            4,  # Increased thickness
            lineType=cv2.LINE_AA
        )

    def _draw_boxes(self, frame: np.ndarray, tracked_detections: sv.Detections) -> None:
        """Draws tracked vehicle bounding boxes and labels.

        Args:
            frame (np.ndarray): The current frame matrix.
            tracked_detections (sv.Detections): Active tracks in the current frame.
        """
        if tracked_detections is None or len(tracked_detections) == 0:
            return

        xyxy = tracked_detections.xyxy
        tracker_id = tracked_detections.tracker_id

        for i in range(len(tracked_detections)):
            bbox = xyxy[i]
            x1, y1, x2, y2 = map(int, bbox)

            # Draw vehicle bounding box rectangle overlay
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                self.config.drawing.BOX_COLOR,
                self.config.drawing.THICKNESS
            )

            # Draw a small filled circle at the bottom-center reference point
            x_center = int((x1 + x2) / 2)
            y_bottom = int(y2)
            cv2.circle(
                frame,
                (x_center, y_bottom),
                radius=4,
                color=self.config.drawing.BOX_COLOR,
                thickness=-1
            )

            # Professional label: "Car #<id>"
            tid_val = int(tracker_id[i]) if tracker_id is not None else 0
            label_text = f"Car #{tid_val}"

            font = self.config.drawing.FONT_FACE
            scale = self.config.drawing.FONT_SCALE
            thickness = self.config.drawing.THICKNESS

            (text_w, text_h), _ = cv2.getTextSize(label_text, font, scale, thickness)

            # Draw label panel background
            cv2.rectangle(
                frame,
                (x1, y1 - text_h - 6),
                (x1 + text_w, y1),
                self.config.drawing.BG_COLOR,
                -1
            )

            # Overlay label text
            cv2.putText(
                frame,
                label_text,
                (x1, y1 - 4),
                font,
                scale,
                self.config.drawing.TEXT_COLOR,
                thickness,
                lineType=cv2.LINE_AA
            )

    def _draw_statistics(
        self,
        frame: np.ndarray,
        total_count: int,
        frame_number: int,
        fps: float = 0.0,
        direction: str = "",
        processing_fps: float = 0.0
    ) -> None:
        """Draws a professional dark-green dashboard card with vehicle count and processing FPS.

        Args:
            frame (np.ndarray): The current frame matrix.
            total_count (int): Cumulative vehicle crossings detected.
            frame_number (int): Sequence index of the current frame (unused, kept for compatibility).
            fps (float): Video FPS (unused, kept for compatibility).
            direction (str): Crossing direction (unused, kept for compatibility).
            processing_fps (float): Actual measured processing FPS.
        """
        font = self.config.drawing.FONT_FACE
        small_scale = self.config.drawing.FONT_SCALE
        large_scale = small_scale * 2.2
        thickness = self.config.drawing.THICKNESS
        dark_green = (0, 80, 0)

        margin_x, margin_y = 20, 20
        padding = 10

        # Measure text sizes
        label_text = "\U0001f697 Total Cars"
        count_text = str(total_count)
        fps_text = f"FPS : {processing_fps:.1f}"

        (lw, lh), _ = cv2.getTextSize(label_text, font, small_scale, thickness)
        (cw, ch), _ = cv2.getTextSize(count_text, font, large_scale, thickness + 1)
        (fw, fh), _ = cv2.getTextSize(fps_text, font, small_scale, thickness)

        card_w = max(lw, cw, fw) + padding * 2
        card_h = lh + ch + fh + padding * 3 + 10

        x0 = margin_x
        y0 = margin_y
        x1 = x0 + card_w
        y1 = y0 + card_h

        # Filled dark-green background card
        cv2.rectangle(frame, (x0, y0), (x1, y1), dark_green, -1)

        # "🚗 Total Cars" label  (emoji won't render in cv2, use plain text fallback)
        label_draw = "Total Cars"
        cur_y = y0 + padding + lh
        cv2.putText(
            frame, label_draw,
            (x0 + padding, cur_y),
            font, small_scale,
            self.config.drawing.TEXT_COLOR,
            thickness, lineType=cv2.LINE_AA
        )

        # Large count number
        cur_y += ch + padding
        cv2.putText(
            frame, count_text,
            (x0 + padding, cur_y),
            font, large_scale,
            self.config.drawing.TEXT_COLOR,
            thickness + 1, lineType=cv2.LINE_AA
        )

        # FPS line
        cur_y += fh + padding
        cv2.putText(
            frame, fps_text,
            (x0 + padding, cur_y),
            font, small_scale,
            self.config.drawing.TEXT_COLOR,
            thickness, lineType=cv2.LINE_AA
        )

    def process_video(self) -> tuple[int, list[CrossingEvent], str]:
        """Runs the sequential processing pipeline over the configuration input video.

        Returns:
            tuple[int, list[CrossingEvent], str]: Total crossed count, list of crossing events, and output video path.

        Raises:
            FileNotFoundError: If the input video path is missing.
            IOError: If OpenCV streams fail to open or read.
        """
        video_path = self.config.paths.INPUT_VIDEO_PATH
        if not video_path.exists():
            logger.critical(f"Input video file not found at: {video_path}")
            raise FileNotFoundError(f"Input video file not found at: {video_path}")

        self.config.create_directories()

        output_filename = self.config.output.ANNOTATED_VIDEO_NAME
        output_video_path = self.config.paths.VIDEOS_DIR / output_filename

        logger.info(f"Opening video source: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.critical("Failed to open OpenCV VideoCapture stream.")
            raise IOError("OpenCV VideoCapture failed to open target video source.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            f"Video Metadata - Dimensions: {width}x{height}, FPS: {fps:.2f}, "
            f"Total Frames: {total_frames}"
        )

        tracker_fps = int(fps) if fps > 0 else 30
        self.tracker = VehicleTracker(frame_rate=tracker_fps, app_config=self.config)
        self.line_flash_frames = 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(output_video_path),
            fourcc,
            fps if fps > 0 else 30.0,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            logger.critical(f"Failed to open output VideoWriter at: {output_video_path}")
            raise IOError(f"OpenCV VideoWriter failed to initialize output stream at {output_video_path}")

        all_crossing_events: list[CrossingEvent] = []
        frame_idx = 0
        processing_fps = 0.0

        try:
            logger.info("Starting sequential frame processing loop...")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                timestamp = frame_idx / fps if fps > 0 else 0.0

                # Measure actual processing FPS
                t_start = time.perf_counter()

                # 1. Pipeline Processing Sequence
                detections = self.detector.detect(frame)
                tracked_detections = self.tracker.update(detections)
                current_count, new_events = self.counter.update(tracked_detections, timestamp)

                all_crossing_events.extend(new_events)

                elapsed = time.perf_counter() - t_start
                processing_fps = 1.0 / elapsed if elapsed > 0 else 0.0

                # 2. Update green flash state
                if len(new_events) > 0:
                    self.line_flash_frames = 3

                # 3. Rendering overlays
                self._draw_line(frame)
                if self.line_flash_frames > 0:
                    self.line_flash_frames -= 1

                self._draw_boxes(frame, tracked_detections)
                self._draw_statistics(
                    frame, current_count, frame_idx,
                    fps, self.config.counting.DIRECTION,
                    processing_fps
                )

                # 4. Save frame
                writer.write(frame)

                if frame_idx % 100 == 0 or frame_idx == total_frames:
                    progress = (frame_idx / total_frames * 100) if total_frames > 0 else 0
                    logger.info(
                        f"Progress: {frame_idx}/{total_frames} frames processed "
                        f"({progress:.1f}%) | Current Total Count: {current_count}"
                    )

            logger.info(
                f"Video processing finished. Total crossed vehicles: {self.counter.total_count}. "
                f"Generated {len(all_crossing_events)} logs."
            )

        except Exception as e:
            logger.exception(f"Fatal exception occurred during video frame loop execution: {e}")
            raise e

        finally:
            cap.release()
            writer.release()
            logger.info("Video Capture and Writer streams released successfully.")

        return self.counter.total_count, all_crossing_events, str(output_video_path)
