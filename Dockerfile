# Python 3.10 sürümünü taban olarak alıyoruz
FROM python:3.10-slim

# Çalışma klasörümüzü belirliyoruz
WORKDIR /app

# Python ortam değişkenleri
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 1) Gereksinimleri kopyalayıp kuruyoruz
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Tüm kodlarımızı (main.py, routers/ ve models/) kopyalıyoruz
COPY . .

# 8000 portunu dışarı açıyoruz
EXPOSE 8000

# Motoru çalıştıracak ana komut
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
