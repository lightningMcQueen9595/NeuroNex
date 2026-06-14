import streamlit as st
import cv2
import numpy as np
import plotly.express as px
import time

st.set_page_config(
    page_title="NeuroNex",
    layout="wide"
)

st.title("⚡ NeuroNex")
st.subheader("Event-Driven Neuromorphic Vision Platform")

st.markdown("""
## Problem Statement

Traditional video analytics systems process every frame continuously,
even when nothing changes in the scene.

This results in:

- High power consumption
- Wasted computation
- Poor efficiency on edge devices

### Our Solution

NeuroNex applies neuromorphic principles.

Instead of processing every frame, it processes only
meaningful events (changes in the scene).

Benefits:

- Reduced compute usage
- Lower power consumption
- Faster response
- Edge-AI friendly architecture
""")

threshold = st.sidebar.slider(
    "Event Threshold",
    5,
    100,
    25
)

start_button = st.button("▶ Start Camera")

frame_placeholder = st.empty()
heatmap_placeholder = st.empty()
analysis_placeholder = st.empty()

metric1, metric2, metric3 = st.columns(3)

if start_button:

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Could not open webcam")
        st.stop()

    prev_gray = None

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        if prev_gray is not None:

            diff = cv2.absdiff(
                gray,
                prev_gray
            )

            events = diff > threshold

            changed_pixels = int(
                np.sum(events)
            )

            total_pixels = events.size

            event_density = (
                changed_pixels /
                total_pixels
            ) * 100

            power_savings = (
                1 -
                changed_pixels /
                total_pixels
            ) * 100

            metric1.metric(
                "Event Density",
                f"{event_density:.2f}%"
            )

            metric2.metric(
                "Changed Pixels",
                changed_pixels
            )

            metric3.metric(
                "Power Savings",
                f"{power_savings:.2f}%"
            )

            fig = px.imshow(
                diff,
                color_continuous_scale="Turbo"
            )

            fig.update_layout(
                height=350,
                margin=dict(
                    l=0,
                    r=0,
                    t=0,
                    b=0
                )
            )

            heatmap_placeholder.plotly_chart(
                fig,
                use_container_width=True
            )

            cv2.putText(
                frame,
                f"Events: {event_density:.2f}%",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            analysis_text = f"""
### Neuromorphic Analysis

#### Traditional System
- Processes 100% of video frames

#### NeuroNex
- Processes only {event_density:.2f}% scene activity

#### Compute Reduction
- {power_savings:.2f}%

#### Estimated Power Savings
- {power_savings:.2f}%
"""

            if event_density < 1:

                analysis_text += """

### Status

🟢 Static Scene

No significant activity detected.

Inference skipped to save power.
"""

            elif event_density < 5:

                analysis_text += """

### Status

🟡 Low Activity

Monitoring mode active.

Minimal computation required.
"""

            else:

                analysis_text += """

### Status

🔴 High Activity

Motion detected.

Neuromorphic processing activated.

Potential inference trigger event.
"""

            analysis_placeholder.markdown(
                analysis_text
            )

        prev_gray = gray

        frame_placeholder.image(
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            ),
            channels="RGB",
            use_container_width=True
        )

        time.sleep(0.03)

    cap.release()