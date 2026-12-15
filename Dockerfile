
# 1. Use Python 3.10 slim image
FROM python:3.10-slim

# 2. Set working directory
WORKDIR /app

# 3. Copy requirements first
COPY requirements.txt .

# 4. Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy source code and dataset
COPY src/ ./src/
COPY data/ ./data/

# 6. Run training script
CMD ["python", "-m", "src.train"]
