"""Alert Management Module for AetherEdge Vehicle Counting & Flow Analysis.

This module provides the AlertManager class, which processes crossing events
and generates standardized log warning notifications.
"""

from loguru import logger

from src.counting.counter import CrossingEvent


class AlertManager:
    """Processes vehicle crossing events to generate and print log warnings."""

    def __init__(self) -> None:
        """Initializes the AlertManager instance."""
        pass

    def generate_alerts(self, events: list[CrossingEvent]) -> list[str]:
        """Generates formatted alert strings from a list of crossing events and logs each.

        Args:
            events (list[CrossingEvent]): Crossing events emitted by the counter.

        Returns:
            list[str]: Standardized warning message logs.
        """
        alerts: list[str] = []
        if not events:
            return alerts

        for event in events:
            # Build standardized alert log string
            alert_msg = (
                f"[{event.timestamp_seconds:.2f}s] Vehicle crossed line | "
                f"ID={event.track_id} | Class={event.vehicle_class} | "
                f"Direction={event.direction}"
            )
            
            # Log the message to terminal using Loguru at warning level
            logger.warning(alert_msg)
            alerts.append(alert_msg)

        return alerts
