# AI-Based Metal Surface Defect Inspection Platform

**Visibility Bots Innovation Lab — AI Summer Fellowship 2026, Computer Vision Engineering Track, Week 6**
Submitted by: Saqlain (BS Artificial Intelligence, The University of Faisalabad, Student ID 2023-BS-AI-098)

An end-to-end AI Visual Quality Inspection Platform: image → quality validation →
preprocessing → classification + defect localization + anomaly detection → severity
scoring → configurable PASS/FAIL/INVALID decision engine → evidence capture → SQLite
inspection database → Streamlit quality-control dashboard.

## 1. Project Title
AI-Based Metal Surface Defect Inspection Platform

## 2. Inspection Problem
Given an image of a brushed-metal product surface, decide whether the surface is
**PASS** (acceptable), **FAIL** (one or more unacceptable visual defects present), or
**INVALID** (the image itself is unreliable — too dark, too blurred, product missing),
and if FAIL, localize and classify the defect(s), estimate their severity, and log
full evidence.

## 3. Product / Domain
Metal surface inspection (see `docs/dataset.md` for full domain framing and why a
metal-surface use case was chosen).

## 4. Defect Types
`scratch`, `crack`, `dent`, `pit`, `contamination` (plus `normal` for defect-free).
See `docs/dataset.md` for full per-class definitions and example renders.

## 5. Dataset
**Synthetic Metal Surface Defect Dataset v1** — 720 procedurally generated images
across 6 classes, with bounding-box + mask annotations, leakage-safe 70/15/15 splits.
Full documentation, quality analysis, and honest limitations: **`docs/dataset.md`**.
Why synthetic instead of a public/real dataset: no GPU, no network path to dataset
mirrors or pretrained-weight servers in this sandbox — explained in the same file.

## 6. Architecture
Full pipeline diagram and design rationale: **`docs/architecture.md`**.

```
visual-inspection-platform/
├── app/
│   ├── main.py                  # CLI entry point: run a single inspection from the command line
│   ├── config.py                # single source of truth for all thresholds
│   ├── pipeline.py              # end-to-end InspectionPipeline orchestrator
│   ├── vision/
│   │   ├── features.py          # HOG+LBP+color feature extraction
│   │   ├── classifier.py        # binary + multiclass RandomForest classifier
│   │   ├── detector.py          # classical candidate-region + classifier detector
│   │   └── anomaly.py           # PCA reconstruction-error anomaly model
│   ├── preprocessing/
│   │   ├── quality.py           # image quality validation (blur/brightness/etc.)
│   │   ├── roi.py               # region-of-interest cropping
│   │   └── transforms.py        # augmentation + preprocessing pipeline
│   ├── inspection/
│   │   ├── decision.py          # configurable PASS/FAIL/INVALID decision engine
│   │   ├── severity.py          # minor/major/critical severity rules
│   │   ├── result.py            # structured inspection result schema
│   │   └── evidence.py          # evidence capture (original/annotated/crops/heatmap)
│   ├── database/
│   │   ├── database.py          # SQLite connection + schema bootstrap
│   │   ├── models.py            # SQL DDL
│   │   └── repository.py        # insert/query helpers
│   └── dashboard/                # Streamlit multi-page app (7 pages)
│
├── training/
│   ├── generate_dataset.py      # synthetic dataset generator
│   ├── prepare_splits.py        # leakage-safe train/val/test splitting
│   ├── train_classifier.py
│   ├── train_anomaly.py
│   └── populate_inspection_history.py
│
├── evaluation/
│   ├── dataset_quality_analysis.py
│   ├── evaluate_classifier.py
│   ├── evaluate_detector.py
│   ├── evaluate_anomaly.py
│   ├── unknown_defect_experiment.py
│   ├── cost_analysis.py
│   ├── performance_analysis.py
│   └── error_analysis.py
│
├── experiments/                 # exp01–exp07, one folder per required experiment
├── tests/                       # 27 automated tests (pytest)
├── models/                      # trained model artifacts (.joblib, gitignored)
├── data/                        # dataset (gitignored — regenerate via training/ scripts)
├── evidence/                    # per-inspection evidence folders (gitignored)
├── docs/                        # all documentation + generated metrics JSON
├── requirements.txt
├── .env.example
└── README.md
```

## 7. Models
| Component | Model | Version |
|---|---|---|
| Classifier (binary + multiclass) | RandomForest on HOG+LBP+color features | `classifier_v1` |
| Detector | Classical candidate-region proposal + classifier scoring | `detector_v1` |
| Anomaly detector | PCA reconstruction error (normal-only training) | `anomaly_v1` |

Why classical CV instead of ResNet/YOLO/CNN-autoencoder: see `docs/dataset.md` §
"Model choice" and `docs/architecture.md`. Empirically justified against SVM/Logistic
Regression in `experiments/exp01_models/`.

## 8. Installation
```bash
cd visual-inspection-platform
pip install -r requirements.txt
```

## 9. Training
Run in order (each step's output feeds the next):
```bash
python3 training/generate_dataset.py          # builds data/raw/ (720 synthetic images)
python3 training/prepare_splits.py             # builds data/train, data/val, data/test
python3 evaluation/dataset_quality_analysis.py # docs/dataset_quality_report.json
python3 training/train_classifier.py           # models/classifier_v1_*.joblib
python3 training/train_anomaly.py              # models/anomaly_v1.joblib
```

## 10. Running the Application
```bash
python3 training/populate_inspection_history.py   # seeds the DB with inspection history for the dashboard
streamlit run app/dashboard/dashboard.py
```
Dashboard pages: 🏠 Dashboard · 🔍 New Inspection · 📋 Inspection History ·
📊 Analytics · 🤖 Model Performance · ⚙️ Settings · 📖 About.

## 11. Inspection Logic
See `docs/architecture.md` and `app/inspection/decision.py`. The decision engine is
fully separate from model inference and is config-driven (`app/config.py`).

## 12. Evaluation Results
| Metric | Value | Source |
|---|---|---|
| Binary classifier accuracy (test) | 100.0% | `docs/classifier_test_metrics.json` |
| Binary classifier defective recall (test) | 100.0% | same |
| Multiclass classifier accuracy (test) | 70.2% | same |
| Detector precision @ IoU 0.5 (test) | 50.0% | `docs/detector_test_metrics.json` |
| Detector recall @ IoU 0.5 (test) | 29.3% | same |
| Anomaly detector precision/recall/F1 (test) | 1.00 / 1.00 / 1.00 | `docs/anomaly_test_metrics.json` |
| Anomaly detector ROC-AUC (test) | 1.00 | same |

Full breakdown, confusion matrices, and per-class metrics in the linked JSON files
and the Final Report.

## 13. Anomaly Detection
Trained on normal-only samples (Requirement 24). Unknown-defect experiment: with
`crack` fully held out of supervised training, the anomaly detector still flags
**100%** of held-out crack images as anomalous, vs 93.3% for the supervised
classifier's binary head (which can only fall back on visual similarity to trained
classes). Full details: `docs/unknown_defect_experiment.json`.

## 14. Performance
Average latency **15.2 ms/image**, throughput **65.8 images/sec** on a single CPU
core — comfortably clears the 60-products/minute (≤1000 ms/product) production
target. Full breakdown: `docs/performance_analysis.json`, `docs/deployment.md`.

## 15. Screenshots
See `screenshots/` (dashboard pages) — captured from a live `streamlit run` session.

## 16. Demo
See the Demo Video deliverable (12–15 min, per the Week 6 spec's required structure)
and Builder Journal for narrative context.

## 17. Known Limitations
1. Dataset is synthetic (see `docs/dataset.md` for full justification and limitations).
2. Detector recall is moderate (29.3% @ IoU 0.5) — dominated by loose box overlap
   rather than complete misses (see `docs/error_analysis.md`).
3. Multiclass classifier struggles specifically on `crack` (see `docs/error_analysis.md`);
   the anomaly detector compensates for this in the decision engine.
4. No physical pixel-to-mm calibration implemented (Requirement 20 bonus item).
5. Classical CV/ML was used instead of deep learning due to sandbox hardware/network
   constraints — see `docs/dataset.md` for the full justification and what a
   GPU-enabled re-implementation would change.

## 18. Future Improvements
- Re-validate on real camera captures before any factory pilot (see `docs/deployment.md`).
- Add a crack-specific shape descriptor to close the F06/F12 error gap (see `docs/error_analysis.md`).
- If GPU access becomes available, swap the classical detector for YOLO and the PCA
  anomaly model for a CNN autoencoder / PatchCore, using the exact same pipeline
  interfaces (`app/vision/*.py`) so the rest of the system (decision engine, database,
  dashboard) needs no changes.
- Multi-defect-per-image support in both the dataset generator and detector.
- Physical calibration for real-world defect-size measurement.

## Automated tests
```bash
python3 -m pytest tests/ -v
```
27 tests covering decision engine, severity math, result schema, image quality
validation, database operations, and evidence capture — none require model
inference (Requirement 53).

## Full requirement-to-file map
| Requirement | Where |
|---|---|
| Dataset + quality analysis | `training/generate_dataset.py`, `evaluation/dataset_quality_analysis.py`, `docs/dataset.md` |
| Train/val/test split, leakage prevention | `training/prepare_splits.py` |
| Augmentation | `app/preprocessing/transforms.py` |
| Classification baseline + multiclass | `training/train_classifier.py`, `evaluation/evaluate_classifier.py` |
| Defect localization | `app/vision/detector.py`, `evaluation/evaluate_detector.py` |
| Defect size / severity | `app/inspection/severity.py` |
| Decision engine | `app/inspection/decision.py` |
| Anomaly detection (normal-only) | `training/train_anomaly.py`, `app/vision/anomaly.py` |
| Supervised vs anomaly comparison | `experiments/exp05_supervised_anomaly/` |
| Unknown-defect challenge | `evaluation/unknown_defect_experiment.py` |
| Confidence threshold analysis | `experiments/exp04_threshold/` |
| Cost analysis | `evaluation/cost_analysis.py` |
| Image preprocessing / ROI / quality validation | `app/preprocessing/` |
| Inspection result schema | `app/inspection/result.py` |
| Evidence capture | `app/inspection/evidence.py` |
| Inspection database | `app/database/` |
| Inspection application + dashboard | `app/dashboard/` |
| 7 required experiments | `experiments/exp01`–`exp07` |
| Robustness testing | `experiments/exp06_robustness/` |
| Performance / throughput analysis | `evaluation/performance_analysis.py`, `docs/deployment.md` |
| Model optimization | `experiments/exp07_optimization/` |
| Automated tests | `tests/test_inspection_logic.py` |
| Error analysis + failure taxonomy | `evaluation/error_analysis.py`, `docs/error_analysis.md` |
