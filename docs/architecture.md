# Architecture

## Pipeline (Requirement 6)

```
Image / Camera
      |
      v
Image Quality Validation   (app/preprocessing/quality.py)
      |
      v
Preprocessing + ROI Crop   (app/preprocessing/roi.py, transforms.py)
      |
      +---------------------------+
      |                           |
      v                           v
Classification + Detection   Anomaly Detection
(app/vision/classifier.py,   (app/vision/anomaly.py)
 app/vision/detector.py)     -- trained on NORMAL only
      |                           |
      +-------------+-------------+
                     v
             Defect Analysis
        (count, area, severity)
     (app/inspection/severity.py)
                     |
                     v
             Decision Engine
        (app/inspection/decision.py)
                     |
              +------+------+
              |             |
              v             v
        PASS/FAIL      INVALID
              |
              v
      Evidence Capture (app/inspection/evidence.py)
              |
              v
      Structured Result (app/inspection/result.py)
              |
              v
      SQLite Database (app/database/)
              |
              v
      Streamlit QC Dashboard (app/dashboard/)
```

Orchestrated end-to-end by `app/pipeline.py::InspectionPipeline.run()`.

## Why vision inference is separate from the decision engine

`app/inspection/decision.py` contains **zero model inference code**. It is a pure
function of already-computed values (defect list, severities, anomaly score) plus a
`DecisionConfig` dataclass. This means:
- An evaluator can change `MAX_DEFECT_COUNT`, `MAX_DEFECT_AREA_RATIO`,
  `ANOMALY_SCORE_THRESHOLD`, or `CRITICAL_DEFECT_CLASSES` in `app/config.py` (or via
  the Settings dashboard page) **without retraining or touching any model file**.
- `tests/test_inspection_logic.py` can unit-test every decision rule (PASS/FAIL/
  INVALID branching, severity math, area-ratio math) **without loading any trained
  model or running inference** — this is what "You are not required to run
  neural-network inference in every unit test" (spec Requirement 53) enables.

## Model choice: classical CV instead of deep learning

No GPU, single CPU core, no network path to pretrained-weight servers (see
`docs/dataset.md` for full justification). The vision layer therefore uses:
- **Classifier**: HOG + LBP + color-histogram features → RandomForest
  (binary NORMAL/DEFECTIVE and multiclass). Chosen empirically over SVM and
  Logistic Regression in Experiment 1.
- **Detector**: background-subtraction candidate-region proposal (classical CV,
  analogous to blob detection used in real industrial inspection systems) +
  classifier-based class/confidence scoring per candidate box — same output
  contract (class, bbox, confidence) as a learned detector like YOLO.
- **Anomaly model**: PCA reconstruction error on illumination-flattened pixel
  vectors — mathematically a linear autoencoder (PCA projection = encoder,
  inverse-transform = decoder), trained on normal-only samples, exactly matching
  the "normal-only training" requirement (Requirement 24) a CNN autoencoder would
  also need to satisfy.

This is a legitimate, deployable pattern: many real production QC systems on
constrained edge hardware use classical-feature + classical-ML pipelines
specifically because of latency and hardware-cost constraints — see
`docs/deployment.md`.

## Model versioning

Tracked in the `model_versions` SQLite table (`app/database/models.py`) — version,
model_type, dataset, trained_date, metrics_json, notes. Every inspection record
stores the exact model_version string that produced it
(`classifier_v1+detector_v1+anomaly_v1`), so a later dashboard/report can trace any
result back to the exact model configuration that generated it.

## Directory structure

See `README.md` for the full annotated tree.
