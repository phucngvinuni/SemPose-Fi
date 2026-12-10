# SemPose-Fi reproducible container (PyTorch 2.12.0 + CUDA 13.0 + cuDNN 9).
FROM pytorch/pytorch:2.12.0-cuda13.0-cudnn9-runtime

ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace/sempose_fi
COPY requirements.txt .
# torch is provided by the base image; install remaining pinned dependencies.
RUN grep -v '^torch==' requirements.txt > /tmp/requirements-extra.txt && \
    pip install --no-cache-dir -r /tmp/requirements-extra.txt && \
    rm /tmp/requirements-extra.txt

COPY . .

# Mount the MM-Fi dataset at runtime:
#   docker run --gpus all \
#       -v /path/to/MMFi_Dataset:/data/MMFi_Dataset \
#       -e DATASET_ROOT=/data/MMFi_Dataset \
#       sempose-fi ./eval.sh p1
CMD ["bash"]
