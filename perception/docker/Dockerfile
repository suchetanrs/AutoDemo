# Task 5 perception image: text-prompted segmentation (Grounding DINO / OWLv2 + SAM 2.1 via
# HF transformers). PyTorch cu128 wheels: needed for the laptop's RTX 5060 (Blackwell, sm_120);
# also runs on the rig's A6000 (sm_86). Weights are NOT baked in: HF_HOME is mounted from
# perception/.cache (git-ignored) by run.sh.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
WORKDIR /demo/perception
