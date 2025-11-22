# Use the image where Llama is ALREADY installed
FROM ghcr.io/abetlen/llama-cpp-python:cpu

# Reset the entrypoint so we can run our own app
ENTRYPOINT []

# Set working directory
WORKDIR /app

# 1. Install basic system tools (and libglib just in case)
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# 2. CRITICAL FIX: Install Headless OpenCV FIRST
# This prevents the "libGL.so.1" error by using a version that doesn't need graphics.
RUN pip install --no-cache-dir opencv-python-headless

# 3. Install the rest of your Python libraries
# (Make sure 'llama-cpp-python' is NOT in requirements.txt)
RUN pip install --no-cache-dir -r requirements.txt

# Copy your code
COPY . .

# Expose the port
EXPOSE 8000

# Run the application
CMD ["python", "A30_AI.py"]