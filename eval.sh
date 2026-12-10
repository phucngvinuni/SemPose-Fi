#!/usr/bin/env bash
# Evaluate released SemPose-Fi checkpoints across BER 0.00--0.50.
# PCK@50 uses torso-diagonal normalization (MM-Fi joints 1--11: R-Hip to L-Shoulder).
# Expected @ BER 0.05:
#   ./eval.sh p1      # -> 252.1 mm / 103.9 mm PA-MPJPE / 63.5% PCK@50
#   ./eval.sh p2      # -> 286.5 mm / 102.9 mm PA-MPJPE / 51.0% PCK@50
#   ./eval.sh p3      # -> 261.0 mm / 103.4 mm PA-MPJPE / 60.4% PCK@50
# Optional: DATASET_ROOT=/path/to/MMFi_Dataset ./eval.sh p1
set -euo pipefail
cd "$(dirname "$0")"

P="${1:-}"
case "$P" in
    p1|p2|p3) ;;
    *)
        echo "Usage: $0 p1|p2|p3" >&2
        exit 1
        ;;
esac

CK="sempose_${P}_adapted.pt"
PY="${PYTHON:-python}"
EXTRA_ARGS=()
if [ -n "${DATASET_ROOT:-}" ]; then
    EXTRA_ARGS+=(--dataset_root "$DATASET_ROOT")
fi

cd code
"$PY" eval_ber_sweep.py \
    --config_file "../configs/${P}.yaml" \
    --model_path "../checkpoints/${CK}" \
    --out "../eval_${P}.txt" \
    "${EXTRA_ARGS[@]}"

echo "--- ${P} result (MPJPE mm / PA-MPJPE mm / torso PCK@50 across BER) ---"
cat "../eval_${P}.txt"
