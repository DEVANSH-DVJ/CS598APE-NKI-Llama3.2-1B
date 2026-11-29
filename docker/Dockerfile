FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
  apt-get install -y --no-install-recommends python3 python3-venv libpython3.12t64 libarchive13t64 libxml2 libgomp1 ca-certificates git && \
  rm -rf /var/lib/apt/lists/*

# Neuron runtime and tools
ADD --chmod=644 https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB \
  /etc/apt/keyrings/neuron.asc
RUN echo 'deb [signed-by=/etc/apt/keyrings/neuron.asc] https://apt.repos.neuron.amazonaws.com noble main' \
    > /etc/apt/sources.list.d/neuron.list && \
  apt-get update && \
  apt-get install -y --no-install-recommends \
    aws-neuronx-runtime-lib=2.34.10.0-ac18d186d \
    aws-neuronx-collectives=2.34.10.0-74eaafac6 \
    aws-neuronx-tools=2.32.28.0-526c2b7f6 && \
  rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/aws/neuron/bin:$PATH

# simulator stack, for run.sh --sim
RUN python3 -m venv /opt/venv-sim && \
  /opt/venv-sim/bin/pip install --no-cache-dir -U pip && \
  /opt/venv-sim/bin/pip install --no-cache-dir torch==2.9.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu && \
  /opt/venv-sim/bin/pip install --no-cache-dir --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.6.0 numpy==2.2.6 ml-dtypes==0.6.0 && \
  /opt/venv-sim/bin/pip install --no-cache-dir pytest==8.4.2 ruff==0.17.0 matplotlib==3.11.2

# device stack, the default venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv && \
  pip install --no-cache-dir -U pip wheel && \
  pip install --no-cache-dir -r /tmp/requirements.txt && \
  rm /tmp/requirements.txt

# target trn1 NeuronCores
ENV NEURON_PLATFORM_TARGET_OVERRIDE=trn1
# repo importable, NxDI patches loaded
ENV PYTHONPATH=/repo/nxdi:/repo
# weights and compiled models
ENV DATA_DIR=/repo/data
