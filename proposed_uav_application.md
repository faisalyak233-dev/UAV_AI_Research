# Proposed UAV Application

## Concept

A UAV camera captures images or video frames. A compatible companion computer preprocesses each frame and runs the trained YOLO26n model. The model outputs object categories, bounding boxes, and confidence scores. Results could be displayed to an operator or logged for later analysis.

## Conceptual flow

UAV camera → image acquisition → preprocessing → YOLO26n inference → object detections → operator display / data logging

Flight stabilization, navigation, and flight-control functions remain separate from the detection model unless future work establishes safe and validated integration.

## Potential use cases

- Aerial traffic observation and vehicle counting
- Pedestrian and road-user monitoring
- Aerial survey and visual scene analysis
- Automated review of drone imagery
- Future edge-AI inference experiments

## Not yet completed

The current project has not demonstrated real-time onboard inference, companion-computer deployment, flight testing, or performance on independently captured UAV imagery.

## Future evaluation

Measure inference latency, throughput, memory, power consumption, thermal behavior, robustness across altitude and camera angles, and detection quality on imagery captured by the target UAV camera. Validate any hardware test in a controlled and safety-reviewed setting.
