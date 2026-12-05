# Model implementation

This document describes the PGSANet modules and release configuration. Equation references follow Section III of the accompanying manuscript.

| Component | Code | Implementation |
| --- | --- | --- |
| Encoder and decoder | `pgsanet/model.py:PGSANet` | Four configurable stages, skip decoder, one bottleneck ABDA, one PAFE after decoding, and ASPP |
| Residual stage | `Residual` | Two 3x3 convolutions with a projection skip |
| Spectral decomposition, Eqs. 1-2 | `SDCB` | Kernel FFT with three radial bands for a 3x3 kernel: DC, axial and diagonal |
| Noise modulation, Eq. 3 | `SDCB` | 3x3, 5x5 and global mean branches; a shared noise map across bands |
| Feature summaries, Eqs. 4 and 6 | `summaries` | Channel mean and maximum produce spatial maps |
| Spectral fusion, Eqs. 5-7 | `SDCB` | Band convolution, noise-conditioned attention and weighted residual fusion; band mixing starts at identity |
| Boundary attention, Eqs. 8-17 | `ABDA` | Absolute Sobel derivatives, confidence convolution, direct query features, unscaled dot-product attention, 3x3 and 5x5 sampled windows, border padding, zero initial offsets and channel projection |
| Prior enhancement, Eqs. 18-24 | `PAFE` | Prior projection, trainable gamma, 7x7 attention and three residual experts with dilation 1/2/3; pixel-wise softmax routing |
| Cross-attention, Eqs. 25-29 | `PAFE` | Query-to-prior attention with sqrt(C) scaling; default pooled K/V grid 16x16; grid=0 uses full-resolution keys and values |
| ASPP | `PGSANet.aspp` | 1x1, dilation 6/12/18 and global mean branches; the pooled branch avoids BatchNorm to support batch size one |
| Class loss, Eq. 30 | `CompositeLoss` | Training-only inverse pixel frequency normalized to mean weight one; weighted CE divided by valid pixels; absent classes receive zero weight |
| Boundary loss, Eq. 31 | `CompositeLoss` | Channel-summed squared error of Sobel boundary maps; excludes neighborhoods touching ignored labels or image borders |
| Physics consistency, Eq. 32 | `physics_alignment`, `CompositeLoss` | Learned prior-to-class projection with softmax, jointly optimized without stop-gradient |
| Loss weights, Eq. 33 | Configuration | Default weights 1 / 1 / 0.1; record the active configuration with each experiment |
| Class palettes | `data.py` | SSS/SAS palettes and class ordering, including SAS Unlabeled and Background |
| Scheduler and checkpoint selection | `train.py` | Cosine warm restarts with T0=20; persistent multiplier halved after each 20 stagnant epochs; early stopping at 60; default monitor mPA |
| Initialization | `PGSANet` | Kaiming convolution initialization, default BatchNorm parameters, zero sampling offsets and identity spectral mixing |
| Augmentation | `SonarDataset` | Paired flips, 90-degree rotations and isotropic affine scaling from 0.8 to 1.2 |

## Dataset and experiment configuration

Provide the physical-prior definitions, channel order, units and normalization with each dataset. Priors used by the model must also be available during inference. Record fixed train/validation/test manifests and acquisition groups to keep evaluation splits separate.

Image preprocessing, stage widths, attention pooling, loss weights, scheduler settings and checkpoint-selection metrics are part of the experiment configuration. Record these together with measured per-class accuracy, parameter counts, FLOPs and timing conditions.

## Validation

See [VALIDATION.md](VALIDATION.md) for the recorded software checks. Synthetic tests validate software behavior; real-dataset experiments are required to measure segmentation accuracy and physical calibration.
