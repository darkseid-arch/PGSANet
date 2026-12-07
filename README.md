# PGSANet: Physics-Guided Spectrum-Adaptive Network

Official PyTorch implementation of **PGSANet** for multi-source sonar image semantic segmentation.

> Zhen Wang, Ke Wang, Chuanlei Zhang, Jianxin Guo and Feng Wang. **PGSANet: Physics-Guided Spectrum-Adaptive Network for Multi-Source Sonar Image Semantic Segmentation**.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Reported Results](#reported-results) | [Citation](#citation) | [License](#license)

## Overview

PGSANet combines spectral adaptation, boundary-aware attention and physical-prior feature enhancement for sonar terrain segmentation.

### Interactive demo

Run a synthetic demonstration without datasets or pretrained weights:

```bash
python demo.py
```

Open `outputs/demo/index.html` for interactive controls. See [DEMO.md](DEMO.md) for installation, configuration and output details. A ready-made [offline report](demo.html) can be downloaded and opened locally.

![PGSANet synthetic demo preview](demo_preview.png)

This example runs the repository model with synthetic demo settings; it does not report real-data accuracy or robustness.

## Method

- SDCB: spectral decomposition of learnable convolution kernels, noise modulation and spatial fusion (Eqs. 1–7).
- ABDA: Sobel boundary cues, confidence prediction, differentiable offset sampling and multiscale attention (Eqs. 8–17).
- PAFE: physical-prior attention, spatial expert routing and semantic-to-physical cross-attention (Eqs. 18–29).
- ASPP, weighted CE, boundary loss, physics consistency, SSS/SAS palettes and metrics.
- Training, checkpoint/resume, validation, held-out evaluation, original-size prediction and CPU tests.

See [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) for module details and configuration.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

Use an isolated Python environment. Install the PyTorch build appropriate for your hardware, then:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Data Preparation

Create separate `train.json`, `val.json`, `test.json` JSON lists. Paths resolve relative to each manifest, not the current working directory:

```json
[
  {"image": "images/001.png", "mask": "masks/001.png", "prior": "priors/001.npy"}
]
```

## Training

```bash
python train.py --config configs/sss.json --train data/sss/train.json --val data/sss/val.json --output runs/sss
python train.py --config configs/sas.json --train data/sas/train.json --val data/sas/val.json --output runs/sas
```

`best.pt` uses validation mPA by default; set `monitor` to `mIoU` for another selection protocol. `last.pt` stores optimizer, scheduler, configuration and random states. Resume with the same configuration and manifests:

```bash
python train.py --config configs/sss.json --train data/sss/train.json --val data/sss/val.json --output runs/sss --resume runs/sss/last.pt
```

## Evaluation

```bash
python evaluate.py --checkpoint runs/sss/best.pt --manifest data/sss/test.json --output runs/sss/test_metrics.json
```

## Inference

```bash
python predict.py --checkpoint runs/sss/best.pt --image data/sss/images/example.png --prior data/sss/priors/example.npy --output predictions
```

## Repository Structure

| Path | Purpose |
| --- | --- |
| `pgsanet/` | Network, losses, datasets and metrics |
| `configs/` | SSS and SAS configurations |
| `train.py`, `evaluate.py`, `predict.py` | Experiment entry points |
| `tools/make_demo.py` | Synthetic pipeline demonstration |
| `tests/` | Automated software checks |
| `docs/` | Implementation and validation records |

## Validation

Run `python -m pytest -q`. Generate synthetic data with `python tools/make_demo.py`. See [docs/VALIDATION.md](docs/VALIDATION.md) for the recorded checks.

## Reported Results

No new benchmark experiments were run for this documentation update. See the paper for reported experimental results.

## Citation

Please cite **PGSANet: Physics-Guided Spectrum-Adaptive Network for Multi-Source Sonar Image Semantic Segmentation**, by Zhen Wang, Ke Wang, Chuanlei Zhang, Jianxin Guo and Feng Wang. Publication identifiers are not included in this release.

## License

A code license is not included in this release.
