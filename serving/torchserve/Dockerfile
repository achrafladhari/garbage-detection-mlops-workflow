FROM pytorch/torchserve:latest-cpu

USER root

# Install ultralytics and dependencies for YOLO
RUN pip install --no-cache-dir \
    ultralytics>=8.0.0 \
    pillow>=9.0.0

USER model-server
