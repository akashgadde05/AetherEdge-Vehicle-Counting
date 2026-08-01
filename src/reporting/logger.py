"""Event Logging Module for AetherEdge Vehicle Counting & Flow Analysis.

This module provides the EventLogger class, which serializes crossing event lists
into CSV files following the requested data schema format.
"""

from dataclasses import asdict
from pathlib import Path

import pandas as pd
from loguru import logger

from app_config import AppConfig, config
from src.counting.counter import CrossingEvent


class EventLogger:
    """Serializes crossing events into Pandas DataFrames and exports them as CSV files."""

    # Headers format mapping to match sample_output_format.csv structure
    CSV_HEADERS: list[str] = [
        "video_name",
        "timestamp_seconds",
        "event_type",
        "vehicle_class",
        "track_id",
        "direction"
    ]

    def __init__(self, app_config: AppConfig = config):
        """Initializes the EventLogger with project paths.

        Args:
            app_config (AppConfig): Configuration object containing folder and file definitions.
        """
        self.config = app_config

    def save_events(self, events: list[CrossingEvent]) -> str:
        """Serializes and writes crossing events to the configured CSV log file.

        Creates an empty CSV with headers only if the input event list is empty.

        Args:
            events (list[CrossingEvent]): List of crossing events recorded during frame processing.

        Returns:
            str: Absolute path to the generated CSV file.

        Raises:
            IOError: If files or folders cannot be created or written.
        """
        # Ensure log storage directory structure exists
        try:
            self.config.paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.error(f"Failed to create logs directory: {e}")
            raise IOError(f"Could not initialize log folder structure at {self.config.paths.LOGS_DIR}: {e}") from e

        # Resolve output path to an absolute path for clear logs
        output_path: Path = (self.config.paths.LOGS_DIR / self.config.output.CSV_LOG_NAME).resolve()

        try:
            # 1. Check if events list contains records
            if not events:
                logger.warning("No crossing events recorded. Creating an empty CSV log with headers only.")
                df = pd.DataFrame(columns=self.CSV_HEADERS)
            else:
                # Convert list of dataclasses to list of dictionaries
                event_dicts = [asdict(event) for event in events]
                
                # Create DataFrame and enforce column order sequence
                df = pd.DataFrame(event_dicts)
                df = df.reindex(columns=self.CSV_HEADERS)

            # 2. Save to CSV file
            logger.info(f"Writing crossing event log to: {output_path}")
            df.to_csv(output_path, index=False)
            logger.info(f"Successfully saved {len(df)} crossing event(s) to {output_path}")
            
            return str(output_path)

        except Exception as e:
            logger.error(f"Failed to write CSV logs to {output_path}: {e}")
            raise IOError(f"Failed to write CSV data to {output_path}: {e}") from e
