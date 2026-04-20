FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

EXPOSE 8000 8501

# Default command serves the API. Override for Streamlit in compose.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

