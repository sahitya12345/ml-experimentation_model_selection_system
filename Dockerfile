FROM python:3.12-slim

LABEL maintainer="Reproducible ML Experimentation and Model Selection System"

WORKDIR /app

# Install OS deps for building wheels (xgboost, etc.)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/

RUN pip install --no-cache-dir -e .

# Default: run the pipeline with the default config
CMD ["python", "-m", "mlflow_experimentation", "--config", "configs/default.yaml"]
