"""CLI Entrypoint for the AetherEdge Vehicle Counting & Flow Analysis project.

This script coordinates directories setup, runs the CV processing loop, logs events
to CSV, generates console alerts, and displays a summary of the results.
"""

from loguru import logger

from app_config import config
from src.reporting.alerts import AlertManager
from src.reporting.logger import EventLogger
from src.video_processor import VideoProcessor


def main() -> int:
    """CLI entry point to execute the vehicle counting pipeline.

    Orchestrates configuration directories setup, frame-by-frame video processing,
    CSV logging, and alerts printing.

    Returns:
        int: Exit status code (0 for success, 1 for failure).
    """
    logger.info("Application Start")

    # 1. Print Startup Banner
    banner = """
========================================================================
   AetherEdge Vehicle Counting & Flow Analysis Pipeline (CLI)
========================================================================
    """
    print(banner)

    try:
        # 2. Setup directories
        logger.info("Initializing output folders...")
        config.create_directories()

        # 3. Instantiate VideoProcessor and execute processing
        logger.info("Pipeline Started")
        processor = VideoProcessor(app_config=config)
        total_count, crossing_events, output_video_path = processor.process_video()
        logger.info("Pipeline Finished")

        # 4. Save events to CSV
        logger.info("Saving events to CSV event logs...")
        event_logger = EventLogger(app_config=config)
        csv_path = event_logger.save_events(crossing_events)

        # 5. Generate and print alerts
        logger.info("Generating system warning alerts...")
        alert_manager = AlertManager()
        alerts = alert_manager.generate_alerts(crossing_events)

        # 6. Print Final Summary
        summary = f"""
========================================================================
                         PROCESSING SUMMARY
========================================================================
Vehicle Count        : {total_count}
Number of Events     : {len(crossing_events)}
Number of Alerts     : {len(alerts)}
Annotated Video Path : {output_video_path}
CSV Log Path         : {csv_path}
========================================================================
        """
        print(summary)
        logger.info("Pipeline execution completed successfully.")
        logger.info("Application Exit")
        
        return 0

    except Exception as e:
        logger.exception(f"Fatal error during pipeline processing: {e}")
        logger.info("Application Exit (Error)")
        
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
