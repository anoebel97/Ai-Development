FROM python:3.11-slim
ARG ORT_PACKAGE=onnxruntime
ENV PYTHONUNBUFFERED=1 HF_HOME=/models
RUN pip install --no-cache-dir ${ORT_PACKAGE} pillow numpy pandas huggingface_hub
WORKDIR /app
COPY index_tags.py .
CMD ["python", "index_tags.py"]
