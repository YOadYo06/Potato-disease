# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies needed for TensorFlow and Pillow
RUN apt-get update && apt-get install -y \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install prisma client
RUN pip install prisma

# Copy the entire application
COPY . .

# Debug: List files to verify schema exists
RUN ls -la
RUN ls -la APIs/
RUN ls -la APIs/prisma/ || echo "APIs/prisma/ not found!"

# Create uploads directory
RUN mkdir -p APIs/uploads

# Generate Prisma Client
# Specify the schema location explicitly
RUN prisma generate --schema=./APIs/prisma/schema.prisma

# Expose the port Heroku will use
EXPOSE $PORT

# Command to run the application
# Heroku provides PORT as environment variable
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}