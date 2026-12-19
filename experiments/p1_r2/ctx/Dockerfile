FROM python:3.10-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR=/tmp/yolo
RUN apt-get update && apt-get install -y git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install torch==2.4.1+cpu torchvision==0.19.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install "numpy<2" ultralytics lvis pycocotools setuptools opencv-python-headless matplotlib git+https://github.com/ultralytics/CLIP.git
WORKDIR /app
COPY . /app
CMD ["/app/run.sh"]
