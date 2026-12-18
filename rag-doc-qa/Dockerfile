FROM python:3.13-slim

# curl is needed by start.sh's backend-ready healthcheck poll.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Pre-download HuggingFace-hosted text embedding model at build time and bake
# it into the image. Without this, it gets lazily fetched from HuggingFace on
# first use (cold start / first upload), which is slow and gets rate-limited
# (429) on Cloud Run's shared egress IPs.
RUN python -c "from langchain_community.embeddings import FastEmbedEmbeddings; FastEmbedEmbeddings(model_name='BAAI/bge-small-en-v1.5')"

COPY . .

RUN chmod +x start.sh

ENV PYTHONUNBUFFERED=1

# Cloud Run injects $PORT (defaults to 8080); Gradio binds to it in start.sh.
EXPOSE 8080

ENTRYPOINT ["./start.sh"]
