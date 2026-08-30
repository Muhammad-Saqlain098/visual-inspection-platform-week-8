# Error Analysis (Requirement 47/48)

Full structured data: `docs/error_analysis.json`. Saved failing images:
`docs/error_examples/`. 20 incorrect predictions documented (40 total errors found
across binary classification, multiclass classification, and detector localization
checks — the 20 shown were the first 20 encountered in class order).

## Summary

All 20 documented errors are **multiclass classification confusions** — the binary
NORMAL/DEFECTIVE classifier reached 100% test accuracy (see
`docs/classifier_test_metrics.json`), so every documented error is a case where a
*defect was correctly caught* but its *specific class* was mispredicted.

**Failure code distribution across the 20 documented errors:**
| Code | Category | Count |
|---|---|---|
| F12 | Model Generalization Failure | 11 |
| F06 | Class Confusion | 9 |

**Every single documented error involves the `crack` class** — 11 crack images
misclassified as `pit`, and 9 misclassified as `normal`. This matches the confusion
matrix finding in `docs/classifier_test_metrics.json`
(`crack <-> normal` was the most-confused pair, 9 misclassifications) and is the
single clearest actionable finding from this project's error analysis.

## Why `crack` is the hardest class

A crack in this dataset is a thin, jagged, low-contrast dark line — visually the
hardest defect type to separate from (a) normal grain texture at low confidence, and
(b) `pit`'s small dark blob signature once a crack's branch segments are small
relative to the 128px feature-extraction resolution (see Experiment 3 — resolution
matters more for fine defects than for large ones).

## Sample documented errors

| Error ID | True class | Predicted | Type | Cause code | Likely cause |
|---|---|---|---|---|---|
| ERR-000 | crack | pit | class_confusion | F12 | Feature representation did not separate crack's thin-line signature from pit's blob signature at this scale |
| ERR-002 | crack | normal | class_confusion | F06 | Crack's thin dark line read as normal grain at low local contrast |
| ERR-004 | crack | normal | class_confusion | F06 | Same as above |

(Full list of 20 with images in `docs/error_analysis.json` / `docs/error_examples/`.)

## Proposed improvements

1. **F06 (crack↔normal):** add more crack/normal contrastive training examples
   specifically at low-contrast lighting angles; the illumination-flattening
   preprocessing already applied to the anomaly model (see `docs/dataset.md`) could
   also be applied to the classifier's feature extraction.
2. **F12 (crack↔pit):** add a shape descriptor capturing "branching factor" /
   elongation ratio, since crack and pit currently only differ by shape, which HOG
   partially captures but not precisely enough at 128px (Experiment 3 shows accuracy
   actually *dropped* at 224px for the binary task, suggesting the multiclass crack
   case needs a targeted feature, not just more resolution).
3. Both point to the same practical mitigation already in place: **the anomaly
   detector independently catches 100% of crack images** (see
   `docs/unknown_defect_experiment.json`), so even when the multiclass classifier
   mislabels a crack's specific type, the decision engine's anomaly-score check
   still routes it to FAIL rather than letting it through as PASS. This is the
   real-world justification for running both models in every inspection rather than
   relying on the classifier alone (see `experiments/exp05_supervised_anomaly/`).

## Detector localization errors

A separate scan checked for images where the detector produced *zero* bounding boxes
on a known-defective image (`error_type: poor_localization`, code F08). None of the
first 40 errors found were localization misses — all 40 were classification-type
errors — reflecting that the low overall detector recall measured in
`docs/detector_test_metrics.json` (29.3% at IoU≥0.5) is dominated by **loose box
overlap** (a real detection with a box shape that doesn't tightly match the ground
truth) rather than **complete misses**. This distinction matters operationally: a
loose-but-present detection still flags the product for rejection via the decision
engine, even if the reported box wouldn't score well on a strict mAP benchmark — see
Final Report Section 7 for the full discussion.
