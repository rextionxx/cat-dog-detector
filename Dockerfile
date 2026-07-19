# Start from a small official Python image
FROM python:3.11-slim

# System libraries that OpenCV needs to run inside the container
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs the container as a non-root user, so point
# the libraries' config folders to /tmp (which is always writable)
ENV YOLO_CONFIG_DIR=/tmp \
    MPLCONFIGDIR=/tmp

# Set the working directory inside the container
WORKDIR /app

# Copy and install the Python requirements first (Docker caches this layer,
# so rebuilding is faster when only the code changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project (app.py, templates/, best.pt)
COPY . .

# The port our Flask app runs on (7860 = Hugging Face Spaces default)
EXPOSE 7860

# Start the app
CMD ["python", "app.py"]
