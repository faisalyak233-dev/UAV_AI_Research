# UAV AI Research — VisDrone YOLO26n

Preliminary research project investigating object detection in drone imagery using YOLO26n and VisDrone2019-DET. The project studies training-data proportion under CPU-based training constraints and proposes a future UAV visual-perception application.

## Current status

- [x] Research environment prepared
- [x] VisDrone dataset converted to YOLO format
- [x] 10% training experiment
- [x] 20% training experiment
- [x] 100% training experiment
- [x] Validation and class-level analysis
- [x] Learning curves, confusion matrix, PR and F1 curve review
- [ ] Harmonized revalidation
- [ ] Test-dev evaluation
- [ ] UAV companion-computer deployment
- [ ] Real UAV imagery evaluation / controlled hardware trials

## Reported results

| Training fraction | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| 10% | 31.38% | 23.66% | 19.38% | 10.22% |
| 20% | 36.45% | 27.29% | 24.38% | 13.24% |
| 100% | 39.0% | 30.4% | 27.6% | 15.1% |

These are preliminary validation results. The project does not claim state-of-the-art performance or completed UAV onboard testing.

## Paper

See [`paper/preliminary_research_report.md`](paper/preliminary_research_report.md) for the report, literature review, methodology, results, comparison, proposed UAV application, limitations, future work, and references.

## Dataset

VisDrone2019-DET is a third-party dataset. Obtain it from the official repository and follow its terms:
- https://github.com/VisDrone/VisDrone-Dataset
- https://docs.ultralytics.com/datasets/detect/visdrone

Do not upload dataset files unless redistribution permission has been confirmed. Include preparation instructions instead.

## Suggested repository layout

```text
UAV_AI_Research/
├── README.md
├── .gitignore
├── requirements.txt
├── paper/
│   ├── preliminary_research_report.md
│   ├── references.bib
│   └── figures/
├── docs/
│   └── proposed_uav_application.md
├── src/
│   ├── train_visdrone.py
│   ├── validate_best_model.py
│   ├── compare_checkpoints.py
│   └── predict_trained_model.py
├── results/
│   ├── experiment_comparison.csv
│   ├── class_metrics.csv
│   └── experiment_notes.md
└── runs/  # Keep large/generated artifacts out of Git by default
```

This is a suggested layout; include only files that exist and are ready to share.

## Environment recorded

- Windows 11
- Python 3.12.10
- Ultralytics 8.4.218
- PyTorch 2.15.0+cpu
- Intel Core i5-8250U
- YOLO26n pretrained checkpoint
- 640 image size, batch 4, 30 epochs, CPU

Verify exact versions and scripts before presenting the repository as fully reproducible.

## Responsible interpretation

This is a research and portfolio project. Detection outputs are not validated for safety-critical decisions or autonomous flight control. Future UAV deployment requires additional evaluation, hardware benchmarking, controlled testing, and safety review.

## Licensing

Choose a repository license only after checking code, pretrained-weight, and dataset redistribution terms. A project license does not override third-party licenses.
