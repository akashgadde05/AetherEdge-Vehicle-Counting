# AetherEdge Vehicle Counting and Flow Analysis Challenge

## Overview
This is a 7-day practical computer vision challenge for shortlisted students in the AetherEdge Student Builders Program.

Your task is to build a working solution that counts vehicle crossing events in fixed-camera video using a predefined virtual line.

## Problem Statement
Using the provided video clip, build a computer vision system that:

- detects vehicles
- tracks or consistently handles vehicle movement
- counts vehicles crossing a predefined virtual line
- produces useful outputs such as counts, event logs, and annotated video
- exposes the solution through a simple deployable interface

## What is a Virtual Line?
A virtual line is an imaginary line drawn inside the video frame.

It does not need to physically exist on the road.

It is simply a defined boundary used for counting.  
When a vehicle moves from one side of that line to the other, it may be counted as one crossing event.

The line for each video is already provided in `line_definitions.json`.

## What does “count once” mean?
You do NOT need to solve real-world identity matching across long time periods.

You only need to count each tracked vehicle once per valid crossing event.

That means:
- if the same tracked object crosses the line, count it once
- do not count it repeatedly over many nearby frames
- your goal is to reduce duplicate counts during the same crossing

## Expected Outputs
Your solution should produce at least the following:

1. Annotated output video or visual result
2. Count summary
3. Event log with timestamps
4. Deployable interface

Optional extra outputs:
- directional counts
- vehicle type summary
- simple dashboard
- CSV export
- charts

## Required Deliverables
Submit all of the following:

- code repository or code package
- short demo video
- short report (2–4 pages or equivalent)
- deployable interface
- event/output files

## Accepted Deployable Formats
You must provide one of these:

- Streamlit app
- Gradio app
- FastAPI endpoint
- Dockerized app

Enterprise-grade MLOps is NOT required.

## Evaluation Rubric (100 points)
- Problem understanding & scoping: 15
- Technical execution: 25
- Counting logic correctness: 20
- Result quality / robustness: 15
- Deployment / usability: 15
- Communication & ownership: 10

## Suggestions
A strong submission should:
- clearly explain its counting logic
- show how duplicate counting is reduced
- explain limitations honestly
- be easy to run or demo

## Constraints
- No face recognition
- No identity matching
- No manual hardcoding of final outputs
- No redistribution of dataset
- Use the provided clip for final evaluation

## Final Advice
Keep it practical.

A simple working solution with clean logic and clear explanation is better than an unfinished advanced system.
