FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

# 1. Installation des outils (fusionné avec docker.io pour réduire les couches)
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    python3-venv \
    git \
    wget \
    curl \
    zstd \
    bc \
    ca-certificates \
    openssh-client \
    docker.io \
    && rm -rf /var/lib/apt/lists/*

# 2. Configuration de l'environnement virtuel Python
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 3. Installation d'Ollama
RUN curl -fsSL https://ollama.com/install.sh | OLLAMA_INSTALL_DIR=/tmp sh

# 4. Configuration SSH pour les agents
RUN mkdir -p /root/.ssh && \
    echo "Host *\n\tStrictHostKeyChecking no\n\tUserKnownHostsFile /dev/null" > /root/.ssh/config

WORKDIR /workspace

# 5. Installation des dépendances Python
RUN pip3 install --upgrade pip
RUN pip3 install --no-cache-dir vllm==0.30.0 vllm-gguf-plugin mini-swe-agent

# PATCH
COPY patches/vllm-gguf-plugin /tmp/vllm-gguf-plugin
RUN cp -r /tmp/vllm-gguf-plugin/vllm_gguf_plugin/* /opt/venv/lib/python3.12/site-packages/vllm_gguf_plugin/ && \
    rm -rf /tmp/vllm-gguf-plugin
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt
 
# 6. Copie du reste du code source
COPY . .

ENV OLLAMA_MODELS=/tmp/ollama

# La commande CMD doit être simple. 
CMD ["python3", "main.py","--config","test.json"]
