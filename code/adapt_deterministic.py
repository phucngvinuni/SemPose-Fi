"""Deterministic label-free TTVQ-A adaptation for SemPose-Fi.

Adapts the CSI encoder, CSI reconstructor, and local environment codebook (C_e)
on unlabeled target-site CSI while co-adapting C_s via EMA and keeping the
receiver-side pose head and IndexCorrector frozen. No target pose labels are
loaded or used during adaptation (saves the final epoch directly).

Usage:
  CUBLAS_WORKSPACE_CONFIG=:4096:8 python adapt_deterministic.py \
      --config ../configs/p1.yaml \
      --dataset_root /path/to/MMFi_Dataset \
      --source ../checkpoints/sempose_p1_source.pt \
      --out    ../p1_adapted.pt \
      --epochs 20
"""
import argparse
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from determinism import enable_determinism
from feeder.mmfi import collate_fn_padd, make_dataset
from model.sempose_fi import load_checkpoint, save_checkpoint
from utils import calculate_error, compute_pck_torso


def build_loader(ds, training, bs, gen=None):
    return DataLoader(
        ds,
        batch_size=bs,
        collate_fn=collate_fn_padd,
        shuffle=training,
        drop_last=training,
        generator=gen if training else None,
        num_workers=0,
    )


@torch.no_grad()
def evaluate(model, val_loader, device, dataset_name):
    model.eval()
    devices = [device] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        mp_list, pamp_list, preds_all, gts_all = [], [], [], []
        for batch in val_loader:
            ph = batch['input_wifi-csi_phase'].to(device)
            am = batch['input_wifi-csi_amp'].to(device)
            gt = batch['output'].to(device)
            pred, _ = model(ph, am)
            pred_np = pred.cpu().numpy()
            gt_np = gt.cpu().numpy()
            preds_all.append(pred_np)
            gts_all.append(gt_np)
            mp, pamp, _, _ = calculate_error(pred_np, gt_np, align=False)
            mp_list += mp.tolist()
            pamp_list += pamp.tolist()
    pck50 = compute_pck_torso(
        np.concatenate(preds_all, axis=0),
        np.concatenate(gts_all, axis=0),
        thresholds=(0.5,),
        align=False,
        dataset=dataset_name,
    )[0]
    return float(np.mean(mp_list)) * 1000, float(np.mean(pamp_list)) * 1000, pck50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument(
        '--dataset_root',
        default=None,
        help='Override dataset_root from config.',
    )
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument(
        '--warmup_epochs',
        type=int,
        default=0,
        help='Optional Phase-1 warmup epochs with C_s EMA frozen.',
    )
    parser.add_argument(
        '--ema_decay',
        type=float,
        default=None,
        help='Optional override for C_s EMA decay during co-adaptation.',
    )
    parser.add_argument(
        '--eval_gt',
        action='store_true',
        help='Diagnostic target-set evaluation per epoch (never used for checkpoint selection).',
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else int(cfg.get('seed', 42))
    enable_determinism(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset_root = args.dataset_root or cfg['dataset_root']

    # Target-site unlabeled CSI only (ground_truth.npy is not read unless --eval_gt is set).
    _, target_ds = make_dataset(
        semi=False,
        dataset_root=dataset_root,
        config=cfg,
        load_train=False,
        load_gt=args.eval_gt,
    )
    gen = torch.Generator().manual_seed(seed)
    bs = min(cfg['max_device_batch_size'], cfg['batch_size'])
    adapt_loader = build_loader(target_ds, training=True, bs=bs, gen=gen)
    eval_loader = build_loader(target_ds, training=False, bs=bs) if args.eval_gt else None

    model = load_checkpoint(args.source, device=device)

    # Freeze receiver-side pose head, IndexCorrector, and gradient updates on C_s
    # (C_s updates solely via EMA when in train mode).
    for mod_name in ('codebook_s', 'pose_head', 'index_corrector'):
        if hasattr(model, mod_name):
            for p in getattr(model, mod_name).parameters():
                p.requires_grad = False

    if args.ema_decay is not None and hasattr(model.codebook_s, '_codebook'):
        model.codebook_s._codebook.decay = args.ema_decay

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    vq_w = float(cfg.get('vq_weight', 1.0))
    recon_w = float(cfg.get('recon_weight', 1.0))
    diff_w = float(cfg.get('diff_weight', 1.0))

    last_metrics = None
    for ep in range(args.epochs):
        model.train()
        model.pose_head.eval()
        model.index_corrector.eval()
        if ep < args.warmup_epochs:
            model.codebook_s.eval()

        ep_loss, n_steps = 0.0, 0
        for batch in adapt_loader:
            ph = batch['input_wifi-csi_phase'].to(device)
            am = batch['input_wifi-csi_amp'].to(device)
            model(ph, am)
            aux = model.last_aux_losses
            if ep < args.warmup_epochs:
                loss = recon_w * aux['recon']
            else:
                loss = (
                    vq_w * aux['vq']
                    + recon_w * aux['recon']
                    + diff_w * aux['diff']
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())
            n_steps += 1

        scheduler.step()

        avg_loss = ep_loss / max(1, n_steps)
        if args.eval_gt:
            mp, pamp, pck = evaluate(model, eval_loader, device, cfg['dataset_name'])
            last_metrics = (mp, pamp, pck, ep)
            print(
                f"[ep {ep:2d}] unsup_loss {avg_loss:.4f} | "
                f"MPJPE {mp:.2f} mm  PA-MPJPE {pamp:.2f} mm  PCK50 {pck:.2f}%",
                flush=True,
            )
        else:
            print(f"[ep {ep:2d}] unsup_loss {avg_loss:.4f}", flush=True)

    # Save the final epoch checkpoint directly (strictly label-free, weights-only safe).
    save_checkpoint(model, args.out)
    if last_metrics is not None:
        mp, pamp, pck, ep = last_metrics
        print(
            f"\nFINAL (ep {ep}): MPJPE {mp:.2f} mm  "
            f"PA-MPJPE {pamp:.2f} mm  PCK50 {pck:.2f}%"
        )
    print(f"Saved -> {args.out}")


if __name__ == '__main__':
    main()
