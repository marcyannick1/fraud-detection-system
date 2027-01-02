FROM python:3.13.5-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt

COPY src/api/main.py ./main.py

CMD ["fastapi", "run", "main.py", "--host", "0.0.0.0", "--port", "8000"]