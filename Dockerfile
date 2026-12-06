FROM python:3.12-slim AS encoder
WORKDIR /app
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir transformers==4.51.3 pillow==11.2.1 numpy==1.26.4 faiss-cpu==1.10.0
COPY scripts/ ./scripts/

FROM nvcr.io/nvidia/tritonserver:25.04-py3 AS server
RUN python3 -m pip install --no-cache-dir --break-system-packages numpy==1.26.4 faiss-cpu==1.10.0

FROM nvcr.io/nvidia/pytorch:25.03-py3 AS encoder-gpu
WORKDIR /app
RUN python3 -m pip install --no-cache-dir transformers==4.51.3 pillow==11.1.0 numpy==1.26.4 faiss-cpu==1.10.0
COPY scripts/ ./scripts/
