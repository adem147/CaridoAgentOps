FROM python:3.11-slim
WORKDIR /
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY . .
CMD ["python", "main.py"]
