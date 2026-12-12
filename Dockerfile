FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt README.md /app/
COPY config /app/config
COPY docs /app/docs
COPY src /app/src

COPY tests ./tests

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["python3", "-m", "zisha_kiln_align", "serve", "--host", "0.0.0.0", "--port", "8000"]
