FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY data/ data/
COPY src/ src/
COPY app/ app/
COPY tests/ tests/
COPY pytest.ini .

# Entraîne le modèle final dans l'image puis vérifie que les tests passent
RUN python src/train.py && python -m pytest

EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--chdir", "app", "app:create_app()"]
