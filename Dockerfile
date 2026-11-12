FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CARELINGO_TRANSLATION_PROVIDER=gemini \
    CARELINGO_TELUGU_FONT=/app/assets/fonts/NotoSansTelugu-Regular.ttf

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 10000
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 300 --graceful-timeout 30 app:app"]
