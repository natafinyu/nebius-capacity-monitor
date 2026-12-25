FROM python:3.12-slim

# nebius CLI needs curl/bash/ca-certificates to install and run.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates bash \
    && rm -rf /var/lib/apt/lists/*

# Install the nebius CLI (https://docs.nebius.com/cli/install).
RUN curl -sSL https://storage.eu-north1.nebius.cloud/cli/install.sh | bash
ENV PATH="/root/.nebius/bin:${PATH}"

WORKDIR /app
COPY requirements.txt requirements-scoring.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-scoring.txt

COPY . .
RUN chmod +x docker/entrypoint.sh

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["docker/entrypoint.sh"]
CMD ["python", "-m", "collector.poller"]
