# VisDrone YOLO26n Experiment Notes

## 1. Project Overview

This project evaluates YOLO26n object detection on the VisDrone2019-DET aerial imagery dataset. The objective is to investigate how training-data proportion affects detection performance and establish a baseline for future UAV-based computer vision applications.

## 2. Development Environment

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| CPU | Intel Core i5-8250U, 1.60 GHz |
| RAM | 16 GB |
| GPU | No dedicated NVIDIA GPU used |
| Python | 3.12.10 |
| PyTorch | 2.15.0+cpu |
| Ultralytics | 8.4.218 |
| Model | YOLO26n |
| Training Device | CPU |

## 3. Dataset

Dataset: VisDrone2019-DET

| Split | Number of Images |
|---|---:|
| Training | 6,471 |
| Validation | 548 |
| Test-dev | 1,610 |

The dataset contains ten object classes, including pedestrians, people, bicycles, cars, vans, trucks, tricycles, awning-tricycles, buses, and motor vehicles.

The reported experiments used the training and validation splits. Test-dev results are not included.

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLO26n |
| Initial Weights | yolo26n.pt |
| Epochs | 30 |
| Image Size | 640 × 640 |
| Batch Size | 4 |
| Device | CPU |
| Dataset Fractions | 10%, 20%, 100% |
| Maximum Detections | 500 |

The 100% experiment used seed 0 and deterministic training settings. Earlier experiments should be checked to confirm matching seed and subset sampling details.

## 5. Training Duration

The full-data experiment completed 30 epochs in approximately 40.105 hours on the Intel Core i5-8250U CPU.

Training duration is hardware-dependent and should not be interpreted as a universal benchmark.

## 6. Reported Validation Results

| Training Fraction | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| 10% | 31.38% | 23.66% | 19.38% | 10.22% |
| 20% | 36.45% | 27.29% | 24.38% | 13.24% |
| 100% | 39.0% | 30.4% | 27.6% | 15.1% |

The 100% training experiment achieved the highest reported metrics across the four measures.

## 7. Interpretation

Increasing the training-data proportion improved the reported validation performance. However, the experiment does not establish that performance will continue to improve proportionally with more data or longer training.

The class-level results reveal stronger performance for cars and weaker performance for bicycles and awning-tricycles.

## 8. Limitations

- Results are based on the validation split, not test-dev.
- Only one 30-epoch schedule was used.
- Repeated runs and statistical variation have not been evaluated.
- Earlier experiments require verification of exact subset sampling and seeds.
- Maximum detections was set to 500, although some validation images contain more annotated objects.
- Literature comparisons are not controlled head-to-head evaluations.
- No onboard UAV deployment or flight testing has been completed.

## 9. Future Work

- Revalidate all checkpoints using identical evaluation settings.
- Investigate higher image resolution and small-object detection improvements.
- Analyze class-specific errors.
- Evaluate the model on VisDrone test-dev.
- Benchmark inference speed and memory on a candidate UAV companion computer.
- Test on independently collected UAV imagery.
- Explore object tracking and edge-AI deployment.

## 10. Research Integrity

This project is a preliminary experimental baseline. It does not claim state-of-the-art performance, real-time onboard UAV inference, or operational flight readiness.

The results should be interpreted within the stated experimental conditions and limitations.
