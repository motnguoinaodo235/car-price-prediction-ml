FROM python:3.10-slim

WORKDIR /app

# Copy requirements và cài đặt
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy data và code
COPY car_sales_data.csv .
COPY AI.py .

# Tạo thư mục output
RUN mkdir -p /app/output

# Chạy script
CMD ["python", "AI.py"]