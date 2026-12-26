# Self-contained image: generates the training data and trains the model while building.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]" \
 && python -m flight_delay.data --out /tmp/flights.csv \
 && MPLBACKEND=Agg python -m flight_delay.train --data /tmp/flights.csv --models-dir /app/models --reports-dir /tmp/reports \
 && rm -rf /tmp/flights.csv /tmp/reports
ENV MODEL_PATH=/app/models/delay_model.joblib
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["python", "-m", "flight_delay.service", "--host", "0.0.0.0", "--port", "8000"]
