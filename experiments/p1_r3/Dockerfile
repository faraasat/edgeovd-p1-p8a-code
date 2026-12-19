FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR=/tmp/yolo HF_HOME=/tmp/hf
RUN apt-get update && apt-get install -y git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install "numpy<2" ultralytics lvis pycocotools setuptools opencv-python-headless transformers git+https://github.com/ultralytics/CLIP.git
WORKDIR /app
COPY . /app
CMD ["/app/run.sh"]
