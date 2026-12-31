FROM python:3.13-slim

# LightGBM needs this system library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
COPY reference ./reference
COPY model ./model

# Don't run as root; data/ holds the prediction log
RUN useradd --create-home appuser && mkdir data && chown appuser data
USER appuser

ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "eta_service.serve:app", "--host", "0.0.0.0", "--port", "8000"]
