"""Channel-robustness evaluation for SemPose-Fi.

Evaluates a SemPose-Fi checkpoint across binary-symmetric-channel bit-error
rates (BER 0.00--0.90) with a fixed channel RNG seed. Reports MPJPE (mm),
PA-MPJPE (mm), and torso-normalized PCK@50 (%) using MM-Fi joints 1--11
(right hip to left shoulder).
"""
import argparse
import os
import sys
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feeder.mmfi import make_dataset, make_dataloader
from model.sempose_fi import load_checkpoint
from utils import calculate_error, compute_pck_torso


def evaluate(model, val_loader, device, dataset_name):
    model.eval()
    mpjpe_list, pampjpe_list = [], []
    preds_all, gts_all = [], []
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    with torch.no_grad():
        for batch_data in val_loader:
            phase = batch_data['input_wifi-csi_phase'].to(device)
            amp = batch_data['input_wifi-csi_amp'].to(device)
            gt = batch_data['output'].to(device)
            pred, _ = model(phase, amp)
            pred_np = pred.cpu().numpy()
            gt_np = gt.cpu().numpy()
            preds_all.append(pred_np)
            gts_all.append(gt_np)
            mpjpe, pampjpe, _, _ = calculate_error(pred_np, gt_np, align=False)
            mpjpe_list += mpjpe.tolist()
            pampjpe_list += pampjpe.tolist()
    avg_mpjpe = sum(mpjpe_list) / len(mpjpe_list)
    avg_pampjpe = sum(pampjpe_list) / len(pampjpe_list)
    pck = compute_pck_torso(
        np.concatenate(preds_all, axis=0),
        np.concatenate(gts_all, axis=0),
        thresholds=(0.5, 0.4, 0.3, 0.2, 0.1),
        align=False,
        dataset=dataset_name,
    )
    return avg_mpjpe, avg_pampjpe, pck


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument(
        "--dataset_root",
        default=None,
        help="Override dataset_root from config_file.",
    )
    parser.add_argument("--out", default="logs/ber_sweep_results.txt")
    args = parser.parse_args()

    with open(args.config_file) as f:
        config = yaml.safe_load(f)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dataset_root = args.dataset_root or config['dataset_root']

    _, val_dataset = make_dataset(
        semi=False,
        dataset_root=dataset_root,
        config=config,
        load_train=False,
        load_gt=True,
    )
    rng = torch.Generator().manual_seed(int(config.get('seed', 42)))
    bs = min(config['max_device_batch_size'], config['batch_size'])
    val_loader = make_dataloader(
        val_dataset, is_training=False, generator=rng, batch_size=bs
    )

    model = load_checkpoint(args.model_path, device=device)
    print(f"Loaded {args.model_path}; trained BER={model.channel_error_rate}")

    rates = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    lines = ["BER    MPJPE(mm)  PA-MPJPE(mm)  PCK50(%)"]
    for r in rates:
        model.channel_error_rate = r
        mpjpe, pampjpe, pck = evaluate(model, val_loader, device, config['dataset_name'])
        line = f"{r:.2f}   {mpjpe * 1000:8.1f}   {pampjpe * 1000:8.1f}      {pck[0]:6.2f}"
        print(line)
        lines.append(line)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, 'w') as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved -> {args.out}")
