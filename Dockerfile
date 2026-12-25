# Python 3.10 sürümünü taban olarak alıyoruz
FROM python:3.10-slim

# Çalışma klasörümüzü belirliyoruz
WORKDIR /app

# Hugging Face önbellek yolu ve CPU performansı için ortam değişkenleri
ENV HF_HOME=/root/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 1) CPU-only PyTorch'u ayrı katmanda kuruyoruz (CUDA indirmesin ve cache'te kalsın)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 2) Mevcut ve yeni gereksinimleri kuruyoruz (SciPy, FastAPI, Transformers vb.)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3) Tüm kodlarımızı (main.py, routers/ ve models/) kopyalıyoruz
COPY . .

# 8000 portunu dışarı açıyoruz
EXPOSE 8000

# Motoru çalıştıracak ana komut
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
