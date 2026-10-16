# MLflow tracking server with the Postgres driver (the official image does not include it).
# Used by docker-compose.dev.yml and deploy/vm1/docker-compose.yml.
FROM ghcr.io/mlflow/mlflow:v3.16.1

RUN pip install --no-cache-dir psycopg2-binary==2.9.13
