# ---------------------------------------------------------------------
# Dockerfile for the Student Job Placement Prediction Streamlit app
# ---------------------------------------------------------------------
FROM python:3.14-slim

# Keep Python from writing .pyc files & buffering stdout (cleaner logs)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY .streamlit/ .streamlit/
COPY src/ src/
COPY app/ app/
COPY models/ models/

EXPOSE 8501

# The slim image has no curl, so use Python for the health check
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

ENTRYPOINT ["streamlit", "run", "app/app.py", \
            "--server.port=8501", \
            "--server.address=0.0.0.0"]