# Scoring service: churn risk, reason codes and the most profitable retention action per subscriber.
FROM python:3.13-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY models/ models/

ENV PYTHONPATH=/app/src
EXPOSE 8000
USER nobody
CMD ["uvicorn", "churn_retention.api:app", "--host", "0.0.0.0", "--port", "8000"]
