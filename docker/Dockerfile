# CPU-only NKI simulator for machines without a Neuron device.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
  apt-get install -y --no-install-recommends python3 python3-venv ca-certificates && \
  rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
ENV PATH=$VIRTUAL_ENV/bin:$PATH
RUN python3 -m venv $VIRTUAL_ENV && \
  pip install --no-cache-dir -U pip && \
  pip install --no-cache-dir torch==2.9.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
  pip install --no-cache-dir --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.6.0 numpy==2.2.6 ml-dtypes==0.6.0 && \
  pip install --no-cache-dir pytest==8.4.2 ruff==0.17.0 huggingface_hub==0.36.2

# simulate the trn1 NeuronCore generation
ENV NEURON_PLATFORM_TARGET_OVERRIDE=trn1
