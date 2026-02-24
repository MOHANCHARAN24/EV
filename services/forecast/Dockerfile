FROM python:3.11-slim

WORKDIR /app

COPY services/forecast/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY shared/ /app/shared/
COPY services/forecast/app/ /app/app/
COPY services/forecast/trained_models/ /app/trained_models/

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
