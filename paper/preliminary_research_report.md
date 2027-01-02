# Evaluating YOLO26n on VisDrone2019-DET Under CPU-Based Training Constraints: A Dataset-Proportion Study and Proposed UAV Application

**Author:** Faisal Yakubu  
**Status:** Preliminary research report / reproducibility draft  
**Version:** 0.1  
**Date:** 27 December 2026

> This is a preliminary experimental report, not a claim of state-of-the-art performance or a completed onboard UAV demonstration. Results use the VisDrone2019-DET validation split. Harmonized revalidation, test-dev evaluation, and UAV hardware trials remain future work.

## Abstract

Unmanned Aerial Vehicles (UAVs) equipped with cameras provide a platform for aerial observation and automated visual analysis. Object detection in drone imagery remains challenging because objects may be small, densely distributed, occluded, or viewed from changing angles. This study evaluates the lightweight YOLO26n object-detection model on VisDrone2019-DET under CPU-based training constraints and investigates how training-data proportion affects validation performance.

Three experiments used 10%, 20%, and 100% of the dataset's 6,471-image training split. Each experiment was configured for 30 epochs, 640 × 640 image size, batch size 4, CPU training, and pretrained YOLO26n weights. The full-data run required approximately 40.105 hours on an Intel Core i5-8250U CPU. Reported validation metrics improved as the training subset increased: the 10% experiment achieved precision 31.38%, recall 23.66%, mAP@50 19.38%, and mAP@50–95 10.22%; the 20% experiment achieved 36.45%, 27.29%, 24.38%, and 13.24%; and the 100% experiment achieved 39.0%, 30.4%, 27.6%, and 15.1%, respectively.

Class-level analysis showed substantially stronger detection of cars than bicycles and awning-tricycles. The confusion matrix also indicated category confusion and missed detections. The results provide an empirical baseline and a reproducible development path for future UAV visual-perception research. A conceptual UAV camera–companion-computer architecture is proposed, while onboard real-time inference and flight trials are identified as future work.

**Keywords:** UAV; drone imagery; object detection; YOLO26n; VisDrone2019-DET; computer vision; edge AI; CPU training; aerial visual perception.

## 1. Introduction

UAVs are increasingly used to capture imagery for observation, surveying, traffic analysis, inspection, and other tasks. Automated interpretation of aerial images can help reduce manual review and produce structured information from captured visual data. However, aerial object detection is difficult because objects may occupy only a small number of pixels, overlap one another, or appear under varying illumination, altitude, and viewing conditions.

VisDrone2019-DET is a benchmark designed for object detection in drone-captured imagery. It includes ten categories and predefined training, validation, and test-dev splits. Its dense scenes and small targets make it relevant for investigating aerial detection performance [1–3].

This project evaluates YOLO26n, a compact detector, using a CPU-based development environment. Rather than proposing a new detector architecture, the study investigates the effect of training-data proportion under a fixed 30-epoch schedule and documents class-level limitations. The work is also positioned as an initial stage toward a UAV-based visual-perception system.

### Aim
To evaluate how the proportion of VisDrone2019-DET training data affects YOLO26n object-detection performance under CPU-based training constraints and to establish an experimental baseline for a proposed UAV application.

### Research questions
1. How does increasing the training-data proportion from 10% to 20% and 100% affect reported detection metrics?
2. Which object categories are detected most and least effectively by the full-data model?
3. What classification and missed-detection patterns are visible in the confusion matrix?
4. What additional evaluation and engineering work is required before considering deployment on a UAV companion computer?

## 2. Literature Review

### 2.1 Aerial detection benchmarks
Du et al. describe the VisDrone-DET2019 challenge and its evaluation of object-detection algorithms on drone imagery [1]. The official VisDrone repository describes imagery captured across multiple cities and environments, with varied object density and visual conditions [2]. Ultralytics documents VisDrone2019-DET as 6,471 training images, 548 validation images, and 1,610 test-dev images across ten object categories [3]. The validation set contains 38,759 annotated instances.

### 2.2 YOLO-based detection for drone imagery
Recent studies adapt YOLO architectures for aerial detection, often adding feature-fusion, attention, or small-object-focused components. CF-YOLO, based on YOLOv11n, reports 44.9% mAP@50 on the VisDrone validation set and discusses improvements for small-target detection [4]. LRDS-YOLO reports 43.6% mAP@50 on VisDrone and emphasizes lightweight design and feature preservation for UAV imagery [5]. Enhanced YOLOv8 research also explores small-object and multi-scale aerial detection [6]. These results indicate that standard compact detectors can be improved, but they are not direct controlled comparisons with this study because architecture, image size, training schedule, augmentation, hardware, and evaluation details may differ.

### 2.3 Public YOLO26n reference experiments
A public GitHub experiment reports YOLO26n results on the same 548-image VisDrone validation split at 640-pixel resolution: mAP@50 0.294, mAP@50–95 0.164, and recall 0.322 [7]. It reports 50-epoch training on an RTX 4050 GPU. This is a relevant reference but not an exact reproduction of this study's 30-epoch CPU configuration. Another public project evaluates YOLO26n export and quantization options for edge inference and compares accuracy and latency across runtime formats [8].

### 2.4 Research positioning
The current study does not introduce a new detection architecture. Its preliminary contribution is a documented dataset-proportion experiment with a fixed epoch count, CPU-based training, reported metrics, class-level error analysis, and a proposed UAV application pathway. Future improvement may investigate small-object handling, image resolution, feature preservation, class-specific errors, and deployment efficiency.

## 3. Materials and Methods

### Dataset
VisDrone2019-DET in YOLO format was used. The split contains 6,471 training images, 548 validation images, and 1,610 test-dev images. Ten categories are represented: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, and motor. The experiments used 10%, 20%, and 100% of the training split. The exact subset sampling method and image lists should be archived for full reproducibility. Test-dev was not used for the results reported here.

### Model and environment
The detector was YOLO26n initialized from pretrained `yolo26n.pt` weights. Recorded environment: Windows 11, Python 3.12.10, Ultralytics 8.4.218, PyTorch 2.15.0+cpu, Intel Core i5-8250U CPU, 16 GB RAM, no dedicated NVIDIA GPU used.

### Training configuration

| Parameter | Value |
|---|---|
| Model | Pretrained YOLO26n |
| Epochs | 30 |
| Image size | 640 |
| Batch size | 4 |
| Device | CPU |
| Dataset fraction | 0.10, 0.20, 1.00 |
| Workers | 2 configured; run log indicated runtime dataloader used 0 |
| Maximum detections | 500 |
| Seed / deterministic | Seed 0 and deterministic True confirmed for 100% run; earlier runs require verification |

The 100% training run completed in approximately 40.105 hours. The run output warned that some validation images contain more than 500 objects while `max_det=500` was retained. This may cap detections on the densest images and should be addressed in a harmonized evaluation.

### Metrics
Precision measures the proportion of predicted detections that are correct; recall measures the proportion of ground-truth objects detected. mAP@50 is mean Average Precision at IoU 0.50. mAP@50–95 averages AP across IoU thresholds 0.50 to 0.95 and is more demanding with respect to localization.

## 4. Results

### Dataset-proportion comparison

| Training proportion | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| 10% | 31.38% | 23.66% | 19.38% | 10.22% |
| 20% | 36.45% | 27.29% | 24.38% | 13.24% |
| 100% | 39.0% | 30.4% | 27.6% | 15.1% |

The full-data model achieved the highest reported value for all four metrics. From 10% to 100%, mAP@50 increased by 8.22 percentage points, mAP@50–95 by 4.88 points, precision by 7.62 points, and recall by 6.74 points. This suggests greater training-data exposure improved performance in this experiment, though gains were not proportional to dataset size and training cost rose substantially.

### Training curves
The 100% experiment's `results.png` shows declining training and validation box, classification, and L1 losses across 30 epochs. Precision, recall, mAP@50, and mAP@50–95 generally increase, with smaller gains in later epochs. The pattern is consistent with stable optimization and does not show obvious severe overfitting in the plots. It does not establish 30 epochs as optimal.

The CSV shows metric peaks at different epochs: precision around epoch 28, recall around epoch 27, mAP@50 at epoch 30, and mAP@50–95 around epoch 26. Metrics differ because they measure different aspects of detection quality.

### Full-data class-level results

| Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Pedestrian | 39.1% | 35.7% | 30.5% | 12.4% |
| People | 41.4% | 25.1% | 22.3% | 7.04% |
| Bicycle | 22.3% | 9.01% | 6.03% | 1.86% |
| Car | 57.0% | 72.9% | 70.1% | 45.2% |
| Van | 41.7% | 32.7% | 31.2% | 20.6% |
| Truck | 41.0% | 26.7% | 25.0% | 15.3% |
| Tricycle | 34.1% | 21.3% | 17.6% | 9.48% |
| Awning-tricycle | 21.0% | 12.8% | 8.97% | 5.35% |
| Bus | 46.9% | 34.7% | 33.2% | 21.9% |
| Motor | 45.7% | 32.8% | 31.0% | 11.6% |

Car detection was strongest; bicycle and awning-tricycle were weakest. This variation suggests the overall metric conceals class-specific limitations. Small size, occlusion, crowding, category similarity, and class imbalance are plausible contributors, but these causes require image-level investigation.

### Confusion matrix observations
The confusion matrix showed 919 true `people` instances predicted as `pedestrian`, and 451 true `pedestrian` instances predicted as `people`. It also showed 1,135 true `car` instances predicted as `van`, and 215 true `van` instances predicted as `car`.

The background row indicated missed ground-truth instances, including 3,828 pedestrians, 2,175 people, and 2,386 cars. These are raw matrix counts and should be interpreted relative to each class's total instance count. The background column has large counts and should not be treated as a straightforward false-positive total without checking the matching and plotting implementation.

### Precision–Recall and F1–Confidence curves
The full-data PR curve reports mAP@50 of 27.6% overall, with car AP@50 70.1%, bus 33.2%, van 31.2%, motor 31.0%, pedestrian 30.5%, and bicycle 6.0%. The F1–Confidence curve reports peak overall F1 of approximately 0.33 at confidence 0.162. This is a candidate threshold for validation-set balance, not a universal deployment threshold. Threshold choice depends on the application-specific costs of false detections and missed objects.

## 5. Comparison with Related Work

| Reference | Model / approach | Reported result | Comparison status |
|---|---|---|---|
| This study | YOLO26n, 30 epochs, 640 px, CPU | VisDrone val: mAP@50 27.6%, mAP@50–95 15.1%, recall 30.4% | Current experiment |
| Public YOLO26n repository [7] | YOLO26n, 50 epochs, 640 px | VisDrone val: mAP@50 29.4%, mAP@50–95 16.4%, recall 32.2% | Same model family, split, and input size; different schedule/hardware |
| CF-YOLO [4] | Modified YOLOv11n | VisDrone val: mAP@50 44.9%, precision 52.8%, recall 43.4% | Different architecture/configuration |
| LRDS-YOLO [5] | Lightweight UAV detector | VisDrone: mAP@50 43.6% | Different architecture/configuration |
| Enhanced YOLOv8 [6] | Small-object/multi-scale modifications | Reports mAP@50 gains on VisDrone | Modified architecture and protocol |

The results are below the cited public YOLO26n baseline and reported modified detectors. This report does not claim state-of-the-art performance or improvement over those methods. The comparison is descriptive because protocols are not fully matched. The defensible contribution at this stage is the dataset-proportion study, CPU training documentation, class-specific error analysis, and proposed UAV pathway. A stronger comparison requires harmonized evaluation, documented seeds and subset lists, and ideally reproduction of a selected baseline.

## 6. Proposed UAV Application

### Concept
A UAV camera captures images or video frames. A compatible companion computer preprocesses each frame and runs YOLO26n inference. The model outputs object categories, bounding boxes, and confidence scores. Results could be displayed to an operator or logged for later analysis.

### Conceptual architecture
**UAV camera → image acquisition → preprocessing → YOLO26n inference on companion computer → object detections → operator display / data logging**

Flight stabilization, navigation, and flight-control systems remain separate from the detection model unless future work establishes safe and validated integration.

### Potential application areas
- Aerial traffic observation and vehicle counting
- Pedestrian and road-user monitoring
- Aerial surveys and visual scene analysis
- Automated review of drone imagery
- Future edge-AI inference experiments

The stronger car detection may make traffic observation a useful initial direction, but overall recall and small-object limitations mean the model is not ready for safety-critical or operational use.

### Deployment requirements
Future deployment work should measure inference latency, throughput, memory, power draw, thermal behavior, detection performance on actual UAV imagery, and robustness to altitude, camera angle, motion blur, lighting, and density. No real-time onboard performance or flight-test results are claimed here.

## 7. Limitations

1. Results use the validation split, not final test-dev.
2. One 30-epoch schedule does not establish optimal training duration.
3. Repeated runs and statistical variation have not been reported.
4. Subset sampling and seed details for earlier runs should be archived.
5. `max_det=500` may cap detections in dense validation images; all checkpoints should be revalidated consistently.
6. Epoch-level CSV metrics and terminal validation values differ slightly; evaluation context should be reconciled.
7. Literature comparisons are not controlled head-to-head tests.
8. The model has not been deployed on a UAV companion computer or evaluated in flight.
9. Error explanations are hypotheses unless supported by targeted image review.

## 8. Future Work

1. Revalidate the three checkpoints with identical settings and a justified `max_det`.
2. Archive subset lists, seeds, environment, scripts, and run metadata.
3. Evaluate on VisDrone test-dev after model selection is complete.
4. Investigate higher resolution and small-object strategies, considering CPU cost.
5. Analyze bicycle, awning-tricycle, pedestrian/people, and car/van errors.
6. Benchmark inference speed, memory, and power on a candidate companion computer.
7. Evaluate on separately collected UAV imagery to investigate domain shift.
8. Explore multi-frame tracking after object detection is sufficiently validated.
9. Develop a monitoring and logging interface.
10. Conduct controlled hardware testing before operational UAV use.

## 9. Conclusion

This preliminary study evaluated YOLO26n on VisDrone2019-DET using 10%, 20%, and 100% of the training split under CPU-based training constraints. The full-data experiment achieved the strongest reported metrics: precision 39.0%, recall 30.4%, mAP@50 27.6%, and mAP@50–95 15.1%. Learning curves showed declining training and validation losses and improving detection metrics over 30 epochs.

Class-level results revealed strong car detection and weaker performance on bicycles and awning-tricycles. The confusion matrix indicated category confusion and missed detections. Comparisons with existing research show stronger results have been reported by other YOLO-based and modified aerial detectors; this work is therefore positioned as a reproducible baseline and dataset-proportion study, not a state-of-the-art claim.

The project establishes a foundation for future UAV computer-vision research. Onboard inference, edge deployment, and flight testing remain future objectives requiring additional evaluation and hardware validation.

## References

[1] D. Du et al., “VisDrone-DET2019: The vision meets drone object detection in image challenge results,” *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops*, 2019, pp. 213–226. DOI: [10.1109/ICCVW.2019.00030](https://doi.org/10.1109/ICCVW.2019.00030).

[2] VisDrone Team, “VisDrone-Dataset: The dataset for drone based detection and tracking,” GitHub repository. [https://github.com/VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset).

[3] Ultralytics, “VisDrone Dataset,” documentation. [https://docs.ultralytics.com/datasets/detect/visdrone](https://docs.ultralytics.com/datasets/detect/visdrone).

[4] “CF-YOLO for small target detection in drone imagery based on YOLOv11 algorithm,” *Scientific Reports*, 2025. [https://www.nature.com/articles/s41598-025-99634-0](https://www.nature.com/articles/s41598-025-99634-0).

[5] “LRDS-YOLO enhances small object detection in UAV aerial images with a lightweight and efficient design,” *Scientific Reports*, 2025. [https://www.nature.com/articles/s41598-025-07021-6](https://www.nature.com/articles/s41598-025-07021-6).

[6] W. Luo and S. Yuan, “Enhanced YOLOv8 for small-object detection in multiscale UAV imagery: Innovations in detection accuracy and efficiency,” *Digital Signal Processing*, article 104964, 2025. DOI: [10.1016/j.dsp.2024.104964](https://doi.org/10.1016/j.dsp.2024.104964).

[7] E. Dogruk, “Small Object Detection on Drone Images (VisDrone + YOLO),” public GitHub repository. [https://github.com/enes-dogruk/visdrone-small-object-detection](https://github.com/enes-dogruk/visdrone-small-object-detection).

[8] “Aerial detection on the edge: YOLO26n on VisDrone,” public GitHub repository. [https://github.com/mttrin93/aerial-edge](https://github.com/mttrin93/aerial-edge).

## Reproducibility checklist

- [ ] Store exact training scripts for each run.
- [ ] Record dataset subset lists and random seeds.
- [ ] Record package versions and hardware details.
- [ ] Revalidate all checkpoints with identical settings.
- [ ] Archive final validation output and CSV files.
- [ ] Add figures with captions and run provenance.
- [ ] Verify full bibliographic metadata.
- [ ] Review dataset and pretrained-weight license terms.
- [ ] Do not upload credentials, private records, or large dataset files.
- [ ] Clearly distinguish completed experiments from proposed UAV deployment.
