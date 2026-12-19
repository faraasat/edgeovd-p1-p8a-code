FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR=/tmp/yolo HF_HOME=/tmp/hf
RUN apt-get update && apt-get install -y git libgl1 libglib2.0-0 curl && rm -rf /var/lib/apt/lists/*
RUN pip install "numpy<2" ultralytics "transformers==4.46.3" opencv-python-headless pillow git+https://github.com/ultralytics/CLIP.git
WORKDIR /app
COPY src /app/src
COPY p8a /app/p8a
CMD ["/app/p8a/run.sh"]
