FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install only the packages needed by the Flask frontend.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "flask>=3.0" "vaderSentiment>=3.3.2" "textblob>=0.17.1" "gunicorn>=21.2.0"

COPY . /app

ENV PORT=5000

EXPOSE 5000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 2 --threads 4 --timeout 120 app:app"]