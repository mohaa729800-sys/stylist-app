# Python 3.11 slim 기반
FROM python:3.11-slim

WORKDIR /app

# PyTorch CPU 전용 설치 (GPU 버전보다 훨씬 가벼움 ~700MB)
RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# 나머지 의존성 설치
COPY requirements.txt .
RUN pip install --no-cache-dir \
    fastapi "uvicorn[standard]" python-multipart \
    Pillow transformers numpy accelerate

# 앱 소스 복사
COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
