# Edge Deployment Analysis

## Measured performance (this sandbox: 1 CPU core, no GPU)

From `evaluation/performance_analysis.py` on the 114-image test set:
- **Average latency: 15.2 ms/image** (P95: 42.8 ms, Max: 48.5 ms)
- **Throughput: 65.8 images/second** on a single CPU core
- **Bottleneck stage: anomaly_analysis** (11.5 ms) closely followed by detection (10.9 ms)
- **Target: 60 products/minute = 1 product/second (≤1000 ms/product)**
- **Result: target is met with over 60x headroom** on a single CPU core

This is a direct consequence of using classical CV + scikit-learn (RandomForest on
precomputed features, PCA projection for anomaly scoring) rather than a deep CNN —
inference is a handful of matrix operations, not a forward pass through millions of
parameters.

## Deployment options compared

| | CPU-only PC | GPU workstation/server | Edge AI device (e.g. Jetson/Coral-class) |
|---|---|---|---|
| **Latency (this pipeline)** | 15.2 ms measured — already far under budget | Would not meaningfully improve a non-GPU-bound classical pipeline | Comparable to CPU-only PC for this model class; real benefit only appears with a CNN/YOLO pipeline |
| **Throughput** | 65.8 img/s single-core; multi-core/process pooling scales near-linearly for this workload | High, but GPU sits idle for a non-tensor workload | Sufficient (60/min target only needs ~1.2 img/s of *sustained* throughput) |
| **Power** | Standard industrial PC power draw (~65-150W) | Highest (GPU adds 150-300W+) | Lowest (5-15W typical) |
| **Cost** | Lowest capital cost | Highest (GPU + server-grade components) | Low-to-moderate (single-board computer class) |
| **Reliability** | High — standard industrial PC hardware, well-understood maintenance | High but adds a thermal/driver failure surface (GPU driver stack) | Depends on device; generally solid for fixed, well-tested pipelines |
| **Deployment complexity** | Low — plain Python/scikit-learn, no CUDA/driver stack | Higher — CUDA, cuDNN, driver version matching | Moderate — cross-compilation/quantization work if a CNN is added later |

## Recommendation for this use case

**A CPU-only industrial PC (or even a low-power edge board) is sufficient and
recommended** for the metal-surface inspection pipeline as built. A GPU workstation
would be **over-provisioned** — this pipeline is CPU-bound on classical feature
extraction and tree-ensemble inference, not GPU-bound tensor math, so a GPU would
mostly sit idle. GPU/edge-AI hardware would become the right choice **only if** a
future iteration moves to a CNN/YOLO-based detector (see `docs/dataset.md` — this
project's current classical-CV choice was itself a hardware-availability workaround,
not a permanent architectural stance).

## Model optimization result (Requirement 52 / Experiment 7)

Compared the production config (200 trees, depth 14, 128px features) against a
pruned config (60 trees, depth 8, 64px features):

| | Before | After | Change |
|---|---|---|---|
| Val accuracy | 97.2% | 95.3% | -1.9 pp |
| Inference | 0.086 ms/img | 0.030 ms/img | **2.93x faster** |
| Model size | 931.7 KB | 208.1 KB | **4.48x smaller** |

Since the pipeline already clears the 60/minute target by a wide margin even with the
unoptimized config, the recommended production setting is the **before** (unoptimized)
config — it gives materially better accuracy at negligible latency cost given the
existing headroom. The optimized config is documented as available for a future
scenario with tighter hardware constraints (e.g. a much lower-power edge board, or
much higher throughput requirements).

## What would be required before a real factory pilot

1. Re-validate every model on real camera captures of the actual product line —
   this project's evaluation is entirely on synthetic data (see `docs/dataset.md`).
2. Re-tune the image-quality-validation thresholds (`app/config.py`) against the real
   camera/lighting rig — the current thresholds were calibrated against synthetic
   texture statistics.
3. Multi-core/process-pool the pipeline if deploying on a multi-camera line (the
   measured 65.8 img/s single-core throughput already has headroom, but a shared PC
   serving several camera stations would need this).
4. Physical calibration for real-world defect-size measurement (Requirement 20's
   bonus item — pixel-to-mm conversion), not implemented in this prototype.
