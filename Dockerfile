FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# docker run --rm -e OPENAI_API_KEY agent-evals --models mock gpt-4o-mini
ENTRYPOINT ["python", "scripts/run_evals.py"]
CMD ["--models", "mock"]
