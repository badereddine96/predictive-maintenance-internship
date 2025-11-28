# =============================================================================
# Predictive Maintenance API - Docker Image
# =============================================================================
# This Dockerfile creates a production-ready container for the FastAPI
# application that serves machine learning predictions for predictive
# maintenance.
#
# Build: docker build -t predictive-maintenance:latest .
# Run:   docker run -p 8000:8000 predictive-maintenance:latest
# =============================================================================

# Use Python 3.12 slim image for smaller size
FROM python:3.12-slim

# Metadata
LABEL maintainer="Data Science Team"
LABEL version="2.0"
LABEL description="Predictive Maintenance API"

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for better caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY api/ ./api/
COPY src/ ./src/
COPY scripts/utils_paths.py ./scripts/utils_paths.py

# Copy model and metrics
COPY models/best_model.joblib ./models/best_model.joblib
COPY reports/model_metrics.json ./reports/model_metrics.json

# Create necessary directories
RUN mkdir -p logs data

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Run the application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
