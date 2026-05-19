# backend/Dockerfile
FROM python:3.11

WORKDIR /app

# This now works because we're already inside ./backend context
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "main.py"]
