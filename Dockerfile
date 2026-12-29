FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY README.md PROJECT_GUIDE.md STUDY_GUIDE.md LICENSE ./

ENV PYTHONPATH=/app/src \
    REPOMIND_EMBEDDINGS=fastembed \
    PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn repomind.api:app --host 0.0.0.0 --port ${PORT}"]
