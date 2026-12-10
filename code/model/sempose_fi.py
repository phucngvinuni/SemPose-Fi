"""SemPose-Fi model architecture and checkpoint utilities.

Dual-codebook semantic CSI transmission model for cross-environment Wi-Fi 3D
human pose estimation:

    CSI (phase + amp, 9 ch) -> CSIEncoder -> channel split Z = [Z_s | Z_e]
      Z_s -> codebook_s (semantic codebook, transmitted over noisy BSC)
          -> IndexCorrector (receiver channel decoder) -> PoseHead -> 3D pose
      Z_e -> codebook_e (local environment codebook, never transmitted)
      [Z_s^q ; Z_e^q] -> CSIReconstructor -> CSI_hat (self-supervised fidelity)
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from vector_quantize_pytorch import VectorQuantize


def compute_nmse(recon, target):
    """Normalized MSE for CSI reconstruction: E[||x - x_hat||^2] / E[||x||^2]."""
    mse = F.mse_loss(recon, target, reduction='none').flatten(1).mean(dim=1)
    power = target.flatten(1).pow(2).mean(dim=1)
    return (mse / (power + 1e-12)).mean()


def compute_perplexity(indices, codebook_size):
    """Codebook utilization diagnostic: exp(entropy) of empirical code usage."""
    probs = torch.bincount(indices.flatten(), minlength=codebook_size).float()
    probs = probs / probs.sum()
    return torch.exp(-(probs * torch.log(probs + 1e-10)).sum())


def difference_loss(z_s_q, z_e_q):
    """Soft orthogonality penalty between pooled Z_s^q and Z_e^q representations.

    Zero-centers and L2-normalizes each representation per feature across the
    batch, then penalizes the mean squared cross-covariance (Bousmalis et al.,
    2016).
    """
    zs = z_s_q.mean(dim=1)
    ze = z_e_q.mean(dim=1)
    zs = F.normalize(zs - zs.mean(dim=0, keepdim=True), p=2, dim=0)
    ze = F.normalize(ze - ze.mean(dim=0, keepdim=True), p=2, dim=0)
    return (zs.t() @ ze).pow(2).mean()


def apply_bit_error(indices, error_rate, codebook_size):
    """Vectorized binary-symmetric-channel (BSC) simulation on codebook indices.

    Each integer index is represented using ceil(log2(codebook_size)) bits;
    each bit is independently flipped with probability `error_rate`, and the
    corrupted index is clamped to [0, codebook_size - 1].
    """
    if error_rate <= 0:
        return indices
    num_bits = max(1, (codebook_size - 1).bit_length())
    shifts = torch.arange(num_bits - 1, -1, -1, device=indices.device)
    bits = (indices.unsqueeze(-1) >> shifts) & 1
    flips = (torch.rand(bits.shape, device=indices.device) < error_rate).long()
    noisy_bits = bits ^ flips
    powers = 2 ** shifts
    noisy = (noisy_bits * powers).sum(dim=-1)
    return torch.clamp(noisy, max=codebook_size - 1)


class IndexCorrector(nn.Module):
    """Transformer-based receiver-side channel decoder for corrupted indices.

    Processes the full received index sequence in a single transformer encoder
    pass and outputs per-position codebook logits, enabling end-to-end joint
    source-channel training via cross-entropy supervision and straight-through
    codebook lookup.
    """
    def __init__(self, seq_len, codebook_size, embed_dim=64, nhead=4, num_layers=2):
        super().__init__()
        self.codebook_size = codebook_size
        self.embedding = nn.Embedding(codebook_size, embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc_out = nn.Linear(embed_dim, codebook_size)

    def forward(self, noisy_indices):
        x = self.embedding(noisy_indices) + self.pos_embedding
        x = self.transformer(x)
        return self.fc_out(x)  # (B, N, codebook_size)


class CSIEncoder(nn.Module):
    """Lightweight 2D convolutional encoder over decoupled phase/amplitude CSI."""
    def __init__(self, in_channels=9, hidden=64, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(latent_dim),
            nn.GELU(),
        )

    def forward(self, x):
        z = self.net(x)  # (B, latent_dim, H', W')
        b, c, h, w = z.shape
        z_seq = z.permute(0, 2, 3, 1).reshape(b, h * w, c)  # (B, N, latent_dim)
        return z_seq, (h, w)


class PoseHead(nn.Module):
    """Regresses 3D skeleton coordinates from recovered semantic codes Z_s^q."""
    def __init__(self, latent_dim, keypoints=17, coor_num=3, hidden=256,
                 dropout=0.2, n_blocks=1):
        super().__init__()
        self.keypoints = keypoints
        self.coor_num = coor_num
        self.pool = nn.AdaptiveAvgPool1d(1)
        layers = [nn.Linear(latent_dim, hidden), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(n_blocks):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, keypoints * coor_num)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, z_s_q):
        pooled = self.pool(z_s_q.transpose(1, 2)).squeeze(-1)  # (B, latent_dim)
        return self.mlp(pooled).view(-1, self.keypoints, self.coor_num)


class CSIReconstructor(nn.Module):
    """Reconstructs input CSI from concatenated semantic and environment codes."""
    def __init__(self, latent_dim, out_channels=9):
        super().__init__()
        self.proj = nn.Linear(latent_dim * 2, latent_dim)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, z_s_q, z_e_q, hw, target_hw):
        b, _, c = z_s_q.shape
        h, w = hw
        fused = self.proj(torch.cat([z_s_q, z_e_q], dim=-1))
        fmap = fused.transpose(1, 2).reshape(b, c, h, w)
        recon = self.deconv(fmap)
        return F.interpolate(recon, size=target_hw, mode='bilinear', align_corners=False)


class SemPoseFi(nn.Module):
    """SemPose-Fi dual-codebook semantic CSI transmission & pose estimator."""
    def __init__(self, image_size=(114, 10), latent_dim=128,
                 codebook_size_s=512, codebook_size_e=512,
                 commitment_weight=0.25, ema_decay=0.8,
                 keypoints=17, coor_num=3, channel_error_rate=0.05,
                 corrector_layers=2, corrector_heads=4,
                 pose_head_hidden=256, pose_head_blocks=1):
        super().__init__()
        assert latent_dim % 2 == 0, "latent_dim must split evenly into Z_s / Z_e"
        self.image_size = tuple(image_size)
        self.latent_dim = latent_dim
        self.split = latent_dim // 2
        self.codebook_size_s = codebook_size_s
        self.codebook_size_e = codebook_size_e
        self.commitment_weight = commitment_weight
        self.ema_decay = ema_decay
        self.keypoints = keypoints
        self.coor_num = coor_num
        self.channel_error_rate = channel_error_rate
        self.corrector_layers = corrector_layers
        self.corrector_heads = corrector_heads
        self.pose_head_hidden = pose_head_hidden
        self.pose_head_blocks = pose_head_blocks

        # Phase (6 ch: cos/sin x 3 antennas) + Amplitude (3 ch) = 9 input channels
        self.encoder = CSIEncoder(in_channels=9, hidden=64, latent_dim=latent_dim)
        self.codebook_s = VectorQuantize(
            dim=self.split,
            codebook_size=codebook_size_s,
            commitment_weight=commitment_weight,
            decay=ema_decay,
        )
        self.codebook_e = VectorQuantize(
            dim=self.split,
            codebook_size=codebook_size_e,
            commitment_weight=commitment_weight,
            decay=ema_decay,
        )
        self.pose_head = PoseHead(
            self.split,
            keypoints=keypoints,
            coor_num=coor_num,
            hidden=pose_head_hidden,
            n_blocks=pose_head_blocks,
        )
        self.reconstructor = CSIReconstructor(self.split, out_channels=9)

        # Infer encoded token sequence length without mutating BatchNorm stats.
        was_training = self.encoder.training
        self.encoder.eval()
        with torch.no_grad():
            _, hw = self.encoder(torch.zeros(1, 9, *self.image_size))
        self.encoder.train(was_training)
        seq_len = hw[0] * hw[1]

        self.index_corrector = IndexCorrector(
            seq_len=seq_len,
            codebook_size=codebook_size_s,
            embed_dim=64,
            nhead=corrector_heads,
            num_layers=corrector_layers,
        )
        self.last_aux_losses = {}

    def get_model_config(self):
        return {
            'image_size': list(self.image_size),
            'latent_dim': self.latent_dim,
            'codebook_size_s': self.codebook_size_s,
            'codebook_size_e': self.codebook_size_e,
            'commitment_weight': self.commitment_weight,
            'ema_decay': self.ema_decay,
            'keypoints': self.keypoints,
            'coor_num': self.coor_num,
            'channel_error_rate': self.channel_error_rate,
            'corrector_layers': self.corrector_layers,
            'corrector_heads': self.corrector_heads,
            'pose_head_hidden': self.pose_head_hidden,
            'pose_head_blocks': self.pose_head_blocks,
        }

    def forward(self, phase_img, amp_img):
        x = torch.cat([phase_img, amp_img], dim=1)  # (B, 9, 114, 10)
        z_seq, hw = self.encoder(x)                 # (B, N, latent_dim)
        z_s, z_e = z_seq[..., :self.split], z_seq[..., self.split:]

        z_s_q, indices_s, vq_loss_s = self.codebook_s(z_s)
        z_e_q, indices_e, vq_loss_e = self.codebook_e(z_e)

        # Transmit semantic indices Z_s over simulated BSC to the receiver
        noisy_indices = apply_bit_error(
            indices_s, self.channel_error_rate, self.codebook_s.codebook_size
        )
        correction_logits = self.index_corrector(noisy_indices)  # (B, N, K)
        soft_codes = F.softmax(correction_logits, dim=-1) @ self.codebook_s.codebook
        hard_codes = self.codebook_s.get_codes_from_indices(
            correction_logits.argmax(dim=-1)
        )
        received_codes = soft_codes + (hard_codes - soft_codes).detach()

        predicted_pose = self.pose_head(received_codes)

        # Local CSI reconstruction from both semantic and environment codes
        recon = self.reconstructor(z_s_q, z_e_q, hw=hw, target_hw=self.image_size)
        recon_loss = F.mse_loss(recon, x)
        correction_loss = F.cross_entropy(correction_logits.transpose(1, 2), indices_s)

        self.last_aux_losses = {
            'vq': vq_loss_s + vq_loss_e,
            'recon': recon_loss,
            'correction': correction_loss,
            'diff': difference_loss(z_s_q, z_e_q),
            'nmse': compute_nmse(recon, x),
            'perplexity_s': compute_perplexity(indices_s, self.codebook_s.codebook_size),
            'perplexity_e': compute_perplexity(indices_e, self.codebook_e.codebook_size),
        }
        feature = received_codes.mean(dim=1)
        return predicted_pose, feature


def save_checkpoint(model, path):
    """Save a weights-only-safe checkpoint containing state_dict and model_config."""
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    payload = {
        'model_config': model.get_model_config(),
        'model_state_dict': {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        },
    }
    torch.save(payload, path)


def load_checkpoint(path, device='cpu', default_config=None):
    """Load a SemPoseFi checkpoint using torch.load(..., weights_only=True)."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(payload, dict) and 'model_state_dict' in payload:
        model_cfg = dict(payload.get('model_config', {}))
        state_dict = payload['model_state_dict']
    else:
        model_cfg = dict(default_config or {})
        state_dict = payload

    if 'image_size' in model_cfg:
        model_cfg['image_size'] = tuple(model_cfg['image_size'])

    model = SemPoseFi(**model_cfg)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device)
