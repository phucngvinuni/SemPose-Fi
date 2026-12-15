# SemPose-Fi: Label-Free Cross-Environment Wi-Fi Pose Estimation via Semantic CSI Transmission

[![Conference](https://img.shields.io/badge/IEEE%20INFOCOM-2027-blue.svg)](https://phucngvinuni.github.io/SemPose-Fi/)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://phucngvinuni.github.io/SemPose-Fi/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.22460-b31b1b.svg)](https://arxiv.org/abs/2612.22460)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code and pretrained checkpoints for **SemPose-Fi: Label-Free Cross-Environment Wi-Fi Pose Estimation via Semantic CSI Transmission** (accepted at IEEE INFOCOM 2027), by *Phuc Hong Nguyen, Toan Gian, and Van-Dinh Nguyen*.

<p align="center">
  <img src="assets/architecture.png" alt="SemPose-Fi architecture" width="96%">
</p>

## Highlights

- **Dual-VQ Semantic Disentanglement:** Separates transferable pose semantics ($\mathcal{C}_s$) from site-specific propagation ($\mathcal{C}_e$), transmitting only compact semantic codeword indices while keeping raw CSI and $\mathcal{C}_e$ on-device.
- **Label-Free Test-Time Adaptation (TTVQ-A):** Adapts the edge encoder, CSI reconstructor, and dual codebooks on unlabeled target-site CSI with zero target pose annotations or calibration hardware while keeping the server-side pose head frozen.
- **Lightweight & Communication-Efficient:** **0.49M** parameters (**146 fps** local inference on a Raspberry Pi 4), **~213×** measured over-the-wire payload reduction (`193 B/frame` vs. `41 KB` raw CSI; `419×` theoretical bit-packed), validated over a **24.6 km** WAN link (**10 fps**, `0.36 ms` server compute), with channel robustness for `BER ≤ 0.2` and graceful fallback at `BER = 0.5`.

---

## Results on MM-Fi (E01–E03 → E04)

All PCK@50 values use torso-diagonal normalization (MM-Fi joints 1–11: right hip to left shoulder).

### Paper Benchmark ([Table I](https://arxiv.org/html/2612.22460v1#S6.T1) — 3-Seed Mean ± Std)

| Protocol | Source MPJPE (mm) ↓ | Source PCK@50 (%) ↑ | Adapted MPJPE (mm) ↓ | Adapted PCK@50 (%) ↑ |
|---|---:|---:|---:|---:|
| **P1** (14 daily actions) | 354.0 ± 2.6 | 28.9 ± 0.6 | **266.4 ± 5.3** | **59.7 ± 1.6** |
| **P2** (13 rehab actions) | 347.0 ± 2.2 | 31.3 ± 0.5 | **294.4 ± 5.2** | **47.3 ± 1.8** |
| **P3** (all 27 actions) | 342.0 ± 2.3 | 32.4 ± 0.6 | **269.9 ± 9.8** | **57.6 ± 2.2** |

*Leave-one-environment-out on P1 averages **225.0 mm** vs. **256.0 mm** source (−12% across E01–E04; −25% on E04).*

### Released Checkpoints (Single-Seed Deterministic Eval @ BER = 0.05)

| Protocol | Checkpoint | MPJPE (mm) ↓ | PA-MPJPE (mm) ↓ | PCK@50 (%) ↑ |
|---|---|---:|---:|---:|
| **P1** | `checkpoints/sempose_p1_adapted.pt` | **252.1** | 103.9 | **63.5** |
| **P2** | `checkpoints/sempose_p2_adapted.pt` | **286.5** | 102.9 | **51.0** |
| **P3** | `checkpoints/sempose_p3_adapted.pt` | **261.0** | 103.4 | **60.4** |

---

## Setup

```bash
# Option A: pinned pip environment (CUDA GPU + matching PyTorch wheel)
pip install -r requirements.txt

# Option B: Docker (PyTorch 2.12.0 + CUDA 13.0 + cuDNN 9)
docker build -t sempose-fi .
```

Download the [MM-Fi dataset](https://ntu-aiot-lab.github.io/mm-fi) (at minimum target scene `E04` for evaluation and TTVQ-A adaptation), then set `dataset_root:` in `configs/p{1,2,3}.yaml` or pass `DATASET_ROOT=/path/to/MMFi_Dataset` at runtime.

---

## 1. Evaluate Released Checkpoints

Evaluation sweeps BSC bit-error rates `BER = 0.00–0.50`:

```bash
DATASET_ROOT=/path/to/MMFi_Dataset ./eval.sh p1
DATASET_ROOT=/path/to/MMFi_Dataset ./eval.sh p2
DATASET_ROOT=/path/to/MMFi_Dataset ./eval.sh p3
```

Or via Docker:

```bash
docker run --gpus all \
    -v /path/to/MMFi_Dataset:/data/MMFi_Dataset \
    -e DATASET_ROOT=/data/MMFi_Dataset \
    sempose-fi ./eval.sh p1
```

Released checkpoints in `checkpoints/`:

| File | Description |
|---|---|
| `checkpoints/sempose_p{1,2,3}_adapted.pt` | Label-free TTVQ-A adapted models (`--epochs 20`, `seed=42`) |
| `checkpoints/sempose_p{1,2,3}_source.pt` | Source models trained on `E01`–`E03` (input to TTVQ-A) |

---

## 2. Label-Free Test-Time Adaptation (TTVQ-A)

`adapt_deterministic.py` adapts the CSI encoder, CSI reconstructor, and local environment codebook ($\mathcal{C}_e$) on unlabeled target-site CSI (`E04`) using $\mathcal{L}_{\mathrm{vq}} + \mathcal{L}_{\mathrm{recon}} + \mathcal{L}_{\mathrm{diff}}$ with `AdamW` (`lr=1e-4`) and `CosineAnnealingLR`, while co-adapting $\mathcal{C}_s$ via EMA and keeping the server-side pose head and `IndexCorrector` frozen.

```bash
cd code
CUBLAS_WORKSPACE_CONFIG=:4096:8 python adapt_deterministic.py \
    --config ../configs/p1.yaml \
    --dataset_root /path/to/MMFi_Dataset \
    --source ../checkpoints/sempose_p1_source.pt \
    --out ../p1_adapted.pt \
    --epochs 20
```

Replace `p1` with `p2` or `p3` for Protocols 2 and 3. Pass `--eval_gt` to log target-set metrics after each epoch.

---

## Repository Structure

```text
assets/        architecture diagram
checkpoints/   released source and adapted checkpoints (P1/P2/P3)
code/          SemPose-Fi model, MM-Fi feeder, BER evaluator, TTVQ-A adaptation
configs/       protocol configs (p1.yaml, p2.yaml, p3.yaml)
eval.sh        one-command evaluation script across BER 0.00--0.50
Dockerfile     reproducible CUDA 13.0 / PyTorch 2.12.0 container
requirements.txt
```

---

## Citation

If you find this code or our paper useful in your research, please cite the [arXiv preprint](https://arxiv.org/abs/2612.22460):

```bibtex
@misc{nguyen2026semposefi,
  author    = {Nguyen, Phuc Hong and Gian, Toan and Nguyen, Van-Dinh},
  title     = {{SemPose-Fi}: Label-Free Cross-Environment {Wi-Fi} Pose Estimation via Semantic {CSI} Transmission},
  year          = {2026},
  eprint        = {2612.22460},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SP},
  url           = {https://arxiv.org/abs/2612.22460},
  note          = {Accepted at IEEE INFOCOM 2027}
}
```
