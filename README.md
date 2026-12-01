# BevNet

Research code, trained checkpoints and benchmark results for **[Compact 3D Object Detection in UAV LiDAR Using Multichannel Geometric Rasters](docs/bevnet-manuscript.pdf)**, by Péter Primusz, Balázs Kisfaludi and Kornél Czimber (submitted to *Drones*, manuscript drones-4711214).

BevNet predicts oriented 3D boxes for 22 WiSAR3D classes from an 18-channel, 0.1 m bird’s-eye-view raster. The 2.41-million-parameter network averaged **70.62 ± 0.47% mAP** and **72.52 ± 0.13% NDS** across three independent training runs. See the [graphical abstract](docs/graphical_abstract.pdf) and the [three-run results](results/three_seed_summary.csv).

## Trained weights

For a first run, use the **18-channel fine-tuned model**. It is the checkpoint used for the detailed detection and orientation analysis. To reproduce the main reported mean, evaluate the three independent scratch models separately and average their scores.

| Weights | Use in the paper |
| --- | --- |
| [18-channel fine-tuned model](models/bevnet-wisar3d-18ch-finetuned.pt) | Detailed evaluation, fine-tuned from seed 3102 |
| [18-channel scratch, seed 3101](models/bevnet-wisar3d-18ch-scratch-seed3101.pt) | Three-run mean |
| [18-channel scratch, seed 3102](models/bevnet-wisar3d-18ch-scratch-seed3102.pt) | Three-run mean |
| [18-channel scratch, seed 3103](models/bevnet-wisar3d-18ch-scratch-seed3103.pt) | Three-run mean |
| [18-channel control, epoch 40](models/bevnet-wisar3d-18ch-control-epoch40.pt) | Paired channel comparison |
| [Seven-channel control, epoch 40](models/bevnet-wisar3d-7ch-control-epoch40.pt) | Paired channel comparison |
| [18-channel warm-start reference](models/bevnet-wisar3d-18ch-warm-start-reference.pt) | Historical reference run |

## Getting started

Install Git LFS before cloning to retrieve the trained weights. From the repository root in a fresh Python 3.10+ environment, run:

```sh
git lfs pull
python -m pip install .
python -m examples.checkpoint_example
python -m examples.checkpoint_example --weights models/bevnet-wisar3d-7ch-control-epoch40.pt
```

The example verifies the recorded SHA-256 digest and runs a CPU forward pass on a synthetic input. Its output describes tensor dimensions. Accuracy requires the benchmark data.

## Reproducing the benchmark

The benchmark is described in Oren Shrout, Ori Nizan, Yizhak Ben-Shabat and Ayellet Tal, “[WiSAR3D – Aerial LiDAR Dataset for 3D Object Detection](https://doi.org/10.1109/WACV61042.2026.00636),” WACV 2026, pp. 6580–6589. The authors provide the [point clouds and labels](https://cgmdata.ece.technion.ac.il/public/data/WiSAR3D/) and the [official benchmark code](https://github.com/oshrout/WiSAR3D).

For BevNet evaluation, use the preserved BEV raster tiles and original WiSAR3D labels. The local `test` directory corresponds to all 1,261 official validation strips. The historical preprocessing chain is only partially reconstructed. Raw survey data and the preserved raster tiles are external to this repository. For raster access, contact the corresponding author at primusz.peter@uni-sopron.hu.

With prepared rasters available, this command runs the seven-channel checkpoint on the first official validation strip using a CPU. It writes the predicted boxes to `output/first-strip/wisar22_predictions.jsonl`. A full benchmark run uses all validation strips.

```sh
python -m scripts.bev.eval_wisar22_official --weights models/bevnet-wisar3d-7ch-control-epoch40.pt --dataset-dir /path/to/BEV --out-dir output/first-strip --split test --device cpu --max-tiles 1
```

Export the fine-tuned model’s predictions on the prepared rasters, then score them with a checkout of the upstream evaluator pinned to `a75f34b5aeccba69e5c2f725f9beb0c640722faa`. Replace the paths with your local copies. Run the second command in an evaluation environment with the upstream dependencies, including nuscenes-devkit.

```sh
python -m scripts.bev.eval_wisar22_official --weights models/bevnet-wisar3d-18ch-finetuned.pt --dataset-dir /path/to/BEV --out-dir output/export --split test --device cuda --conf 0.01 --win 256 --overlap 64 --infer-batch-size 1 --max-boxes-per-frame 500 --postprocess-config configs/postprocess.json
python -m scripts.bev.audit_wisar_numerical_parity --upstream-root /path/to/WiSAR3D --evaluation-dir output/export --dataset-dir /path/to/BEV --raw-labels-dir /path/to/WiSAR3D/labels/label --out-dir output/audit
```

For the epoch-40 controls, use `bevnet-wisar3d-18ch-control-epoch40.pt` (18 channels) and `bevnet-wisar3d-7ch-control-epoch40.pt` (seven channels), with a separate output directory for each. To repeat the uncalibrated comparison, omit `--postprocess-config` and use the common defaults `--score-mode hm --nms-iou 0.20`. Both checkpoints should be scored with the same original labels. The authoritative aggregate values are under `upstream` in the audit’s `comparison.json`.

| Validation protocol at epoch 40 | 18 channels, mAP | Seven channels, mAP | Difference |
| --- | ---: | ---: | ---: |
| Historical calibration | 64.65% | 56.34% | +8.31 points |
| Without calibration | 65.19% | 55.54% | +9.65 points |

The two models used different learning-rate schedules. These differences describe one pair of checkpoints. The [calibrated results](results/full_validation_AB.csv) and [uncalibrated metrics, settings and hashes](results/uncalibrated_verified.json) record the underlying values.

## Repository contents

- [Model and training code](bordereye/ml/bev) retains the original Python namespace. Run `python -m bordereye.ml.bev.training.train_bev --help` for the training interface.
- [Configurations](configs) include the scratch training recipe, normalization and historical post-processing settings. The three main runs used seeds 3101, 3102 and 3103.
- [Checkpoint registry](models/registry.json) gives the role, selected epoch and SHA-256 digest of each of the seven Git LFS files. The warm-start and fine-tuned models are reported separately from the three-run mean.
- [Results](results) include per-class scores, published baseline comparisons, geometric errors and the exploratory channel-omission pilot. The pilot tables use the channel names from Figure 1 and zero-based indices. Each `omit_NN` run was retrained with channel NN omitted.
- [Official split files](bordereye/ml/bev/data/official_splits) identify the benchmark frames.

The code is derived from the BorderEye WiSAR3D research snapshot. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [CITATION.cff](CITATION.cff).
