"""Deterministic execution setup for SemPose-Fi.

Import and call `enable_determinism(seed)` at the top of training or
adaptation entry points before creating CUDA tensors or DataLoaders.

Notes:
  * Bit-identical reproducibility holds on the same GPU architecture, CUDA,
    cuDNN, and PyTorch versions. Different GPUs or library versions may exhibit
    minor floating-point differences due to kernel selection and reduction order.
  * `warn_only=True` keeps compatibility with CUDA ops that do not provide a
    deterministic backward kernel (e.g., `nll_loss2d` during supervised source
    training). During TTVQ-A adaptation, the cross-entropy channel-correction
    term is excluded from backpropagation because `index_corrector` is frozen.
  * DataLoaders should use `num_workers=0` and an explicit seeded `Generator`.
"""
import os
import random

# Set before the first CUDA context is created.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch


def enable_determinism(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(
        f"[determinism] enabled (seed={seed}, "
        f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')})"
    )
