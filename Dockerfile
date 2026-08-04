FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

ENV VALHALLA_AI_HOST=0.0.0.0
ENV VALHALLA_AI_PORT=8090
EXPOSE 8090

CMD ["uvicorn", "valhalla_ai.main:app", "--host", "0.0.0.0", "--port", "8090"]
