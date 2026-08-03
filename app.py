"""Streamlit Dashboard Application for AetherEdge Vehicle Counting & Flow Analysis.

This module provides the web dashboard user interface, allowing visual monitoring
of vehicle counts, event lists, generated alerts, and the annotated video stream.
"""

from dataclasses import asdict
import time
import streamlit as st
import pandas as pd

from app_config import config
from src.reporting.alerts import AlertManager
from src.reporting.logger import EventLogger
from src.video_processor import VideoProcessor


@st.cache_resource
def get_processor() -> VideoProcessor:
    """Caches the heavy VideoProcessor instance to prevent reloading weights on every run.

    Returns:
        VideoProcessor: The cached pipeline processor wrapper.
    """
    return VideoProcessor(app_config=config)


def reset_session_state() -> None:
    """Clears all processing-related session state keys to reset the dashboard."""
    keys_to_clear = [
        "processed",
        "total_count",
        "events",
        "output_video_path",
        "csv_path",
        "elapsed_time",
        "alerts",
        "video_bytes",
        "csv_bytes",
    ]
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]


def main() -> None:
    """Entry point to configure and render the Streamlit user interface dashboard."""
    # 1. Page Configuration using parameters from AppConfig
    st.set_page_config(
        page_title=config.streamlit.PAGE_TITLE,
        page_icon=config.streamlit.PAGE_ICON,
        layout=config.streamlit.LAYOUT,
        initial_sidebar_state=config.streamlit.INITIAL_SIDEBAR_STATE
    )

    # 2. Header Section
    st.title(f"{config.streamlit.PAGE_ICON} {config.streamlit.PAGE_TITLE}")
    st.markdown(
    """
    Welcome to the **Vehicle Counting and Flow Analysis** dashboard.

    This application was developed as a solution for the **AetherEdge Vehicle Counting Challenge** under the Student Builders Program.

    The system uses **YOLOv8** for vehicle detection, **ByteTrack** for multi-object tracking, and a virtual line-crossing algorithm to count unique car crossings while generating annotated videos, alerts, and event logs.
    """
)
    st.divider()

    # 3. Sidebar Panel Configuration (Configuration Settings Display Only)
    st.sidebar.title("🔧 Pipeline Configuration")
    st.sidebar.write("Review the currently loaded system config settings:")
    
    st.sidebar.metric(label="YOLO Model Name", value=config.model.MODEL_NAME)
    st.sidebar.metric(label="Device Mode", value=config.model.DEVICE)
    st.sidebar.metric(label="Confidence Threshold", value=f"{config.model.CONFIDENCE_THRESHOLD:.2f}")
    st.sidebar.metric(label="IoU Threshold", value=f"{config.model.IOU_THRESHOLD:.2f}")
    st.sidebar.metric(label="Crossing Line Y", value=f"y = {config.counting.LINE_COORDINATES[0][1]}")
    st.sidebar.metric(label="Target Direction", value=config.counting.DIRECTION.replace("_", " ").title())

    # Reset Button in Sidebar
    st.sidebar.divider()
    if st.sidebar.button("🔄 Reset Dashboard", use_container_width=True):
        reset_session_state()
        st.rerun()

    # Main dashboard container
    dashboard_container = st.container()

    with dashboard_container:
        st.subheader("Run Vehicle Counting")
        process_button = st.button(
            "🚀 Process Video",
            type="primary",
            use_container_width=True
        )

        st.divider()

        # --- Processing Logic ---
        if process_button:
            # 4. Processing Video Pipeline with progress spinner & elapsed time tracking
            with st.spinner("Processing video frames... This may take a moment depending on hardware."):
                try:
                    # Retrieve the cached processor
                    processor = get_processor()
                    
                    # Reset the counter internal state to support clean re-runs
                    processor.counter.total_count = 0
                    processor.counter.counted_ids.clear()
                    processor.counter.track_history.clear()
                    processor.counter.last_seen.clear()
                    processor.counter.frame_count = 0

                    start_time = time.time()
                    total_count, events, output_video_path = processor.process_video()
                    elapsed_time = time.time() - start_time

                    # Save log events using EventLogger
                    event_logger = EventLogger(app_config=config)
                    csv_path = event_logger.save_events(events)

                    # Generate alerts strings lists
                    alert_manager = AlertManager()
                    alerts = alert_manager.generate_alerts(events)

                    # Read video and CSV bytes for download buttons
                    with open(output_video_path, "rb") as video_file:
                        video_bytes = video_file.read()
                    with open(csv_path, "rb") as csv_file:
                        csv_bytes = csv_file.read()

                    # Store everything in session state
                    st.session_state.processed = True
                    st.session_state.total_count = total_count
                    st.session_state.events = events
                    st.session_state.output_video_path = output_video_path
                    st.session_state.csv_path = csv_path
                    st.session_state.elapsed_time = elapsed_time
                    st.session_state.alerts = alerts
                    st.session_state.video_bytes = video_bytes
                    st.session_state.csv_bytes = csv_bytes

                except Exception as e:
                    st.exception(e)
                    st.error(
                        f"An error occurred while executing the vehicle counting pipeline: {e}. "
                        "Please check backend server logs for more details."
                    )

        # --- Display Logic ---
        if st.session_state.get("processed", False):
            # Retrieve from session state
            total_count = st.session_state.total_count
            events = st.session_state.events
            output_video_path = st.session_state.output_video_path
            elapsed_time = st.session_state.elapsed_time
            alerts = st.session_state.alerts
            video_bytes = st.session_state.video_bytes
            csv_bytes = st.session_state.csv_bytes

            # 5. Render Metric Cards (including processing latency)
            st.success("🎉 Video Processing Completed Successfully!")
            
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            with metric_col1:
                st.metric(label="Total Crossed Count", value=total_count)
            with metric_col2:
                st.metric(label="Total Alerts Generated", value=len(alerts))
            with metric_col3:
                st.metric(label="Events Logged", value=len(events))
            with metric_col4:
                st.metric(label="Processing Time", value=f"{elapsed_time:.1f}s")

            st.divider()

            # 6. Tab Layout for polished content rendering
            tab_video, tab_logs, tab_alerts = st.tabs([
                "📹 Video & Downloads",
                "📊 Event Logs",
                "🚨 System Alerts"
            ])

            with tab_video:
                video_col, download_col = st.columns([2, 1])

                with video_col:
                    st.subheader("📹 Annotated Output Video")
                    # Uses the stored video bytes for playback
                    try:
                        st.video(video_bytes)
                    except Exception as ve:
                        st.error(f"Could not load output video for visualization: {ve}")

                with download_col:
                    st.subheader("📥 Export Deliverables")
                    st.write("Download generated video data and event CSV logs:")
                    
                    # Annotated Video Download Button (uses stored bytes, no reprocessing)
                    st.download_button(
                        label="Download Annotated Video (MP4)",
                        data=video_bytes,
                        file_name=config.output.ANNOTATED_VIDEO_NAME,
                        mime="video/mp4",
                        use_container_width=True,
                        key="download_video"
                    )

                    # Event Log CSV Download Button (uses stored bytes, no reprocessing)
                    st.download_button(
                        label="Download Events Log (CSV)",
                        data=csv_bytes,
                        file_name=config.output.CSV_LOG_NAME,
                        mime="text/csv",
                        use_container_width=True,
                        key="download_csv"
                    )

            with tab_logs:
                st.subheader("📊 Event Logger Output")
                if events:
                    event_dicts = [asdict(e) for e in events]
                    events_df = pd.DataFrame(event_dicts)
                    with st.expander("View Event Log Table", expanded=True):
                        st.dataframe(events_df, use_container_width=True)
                else:
                    st.info("No events registered to log.")

            with tab_alerts:
                st.subheader("🚨 Generated System Alerts")
                if alerts:
                    alert_list_md = "\n".join([f"- `{a}`" for a in alerts])
                    with st.expander("View Alert Warning Logs", expanded=True):
                        st.markdown(alert_list_md)
                else:
                    st.info("No alerts generated.")

        else:
            # Default view when the page launches without clicking the process button
            st.info("👈 Click the 'Process Video' button above to start frame pipeline computations.")


if __name__ == "__main__":
    main()