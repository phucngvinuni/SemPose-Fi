# SemPose-Fi — Official Code & Checkpoints

Official evaluation and label-free Test-Time Vector-Quantization Co-Adaptation
(TTVQ-A) release for **SemPose-Fi: Label-Free Cross-Environment Wi-Fi Pose
Estimation via Semantic CSI Transmission** (IEEE INFOCOM 2027).

| Protocol | MPJPE @ BER 0.05 | PA-MPJPE @ BER 0.05 | Torso PCK@50 @ BER 0.05 |
|---|---:|---:|---:|
| **P1** (14 daily actions) | **252.1 mm** | 103.9 mm | 63.5 % |
| **P2** (13 rehab actions) | **286.5 mm** | 102.9 mm | 51.0 % |
| **P3** (all 27 actions) | **261.0 mm** | 103.4 mm | 60.4 % |

---

## Setup

```bash
# Option A: pinned pip environment (CUDA GPU + matching PyTorch wheel)
pip install -r requirements.txt

# Option B: Docker (PyTorch 2.12.0 + CUDA 13.0 + cuDNN 9)
docker build -t sempose-fi .
```

Download the [MM-Fi dataset](https://ntu-aiot-lab.github.io/mm-fi) (at minimum
target scene `E04` for evaluation and TTVQ-A adaptation), then set
`dataset_root:` in `configs/p{1,2,3}.yaml` or pass
`DATASET_ROOT=/path/to/MMFi_Dataset` at runtime.

---

## 1. Evaluate Released Checkpoints

Evaluation sweeps channel bit-error rates `BER = 0.00–0.90`:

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

`adapt_deterministic.py` adapts the CSI encoder, CSI reconstructor, and local
environment codebook ($\mathcal{C}_e$) on unlabeled target-site CSI (`E04`)
using $\mathcal{L}_{\mathrm{vq}} + \mathcal{L}_{\mathrm{recon}} +
\mathcal{L}_{\mathrm{diff}}$ with `AdamW` (`lr=1e-4`) and
`CosineAnnealingLR`, while co-adapting $\mathcal{C}_s$ via EMA and keeping the
receiver-side pose head and `IndexCorrector` frozen.

```bash
cd code
CUBLAS_WORKSPACE_CONFIG=:4096:8 python adapt_deterministic.py \
    --config ../configs/p1.yaml \
    --dataset_root /path/to/MMFi_Dataset \
    --source ../checkpoints/sempose_p1_source.pt \
    --out ../p1_adapted.pt \
    --epochs 20
```

Replace `p1` with `p2` or `p3` for Protocols 2 and 3. Pass `--eval_gt` if you
wish to print target-set metrics after each epoch.

---

## Repository Structure

```text
checkpoints/   released source and adapted checkpoints (P1/P2/P3)
code/          SemPose-Fi model, MM-Fi feeder, BER evaluator, TTVQ-A adaptation
configs/       protocol configs (p1.yaml, p2.yaml, p3.yaml)
eval.sh        one-command evaluation script across BER 0.00--0.90
Dockerfile     reproducible CUDA 13.0 / PyTorch 2.12.0 container
requirements.txt
```

---

## Citation

If you find this code or our paper useful in your research, please cite:

```bibtex
@inproceedings{nguyen2027semposefi,
  author    = {Nguyen, Phuc Hong and Gian, Toan and Nguyen, Van-Dinh},
  title     = {{SemPose-Fi}: Label-Free Cross-Environment {Wi-Fi} Pose Estimation via Semantic {CSI} Transmission},
  booktitle = {IEEE Conference on Computer Communications (INFOCOM)},
  year      = {2027}
}
```
