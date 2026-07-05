FROM docker.io/rocm/pytorch:latest

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    python -c "import torch, torchvision; assert 'rocm' in torch.__version__, 'torch подменён: '+torch.__version__; print('OK ROCm torch:', torch.__version__)"

WORKDIR /workspace
