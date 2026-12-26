# Image for xiaobrain only. It installs just what xiaobrain imports, so it stays
# small enough for the cheapest cloud machines.
#   docker build -f deploy/Dockerfile -t xiaobrain .
FROM python:3.13-slim

WORKDIR /app
COPY deploy/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY xiaobrain/ xiaobrain/

# Memory, logs and the Xiaomi login token live on the mounted volume.
ENV XIAOBRAIN_DATA_DIR=/data \
    XIAOBRAIN_ADMIN_HOST=0.0.0.0 \
    XIAOBRAIN_ADMIN_PORT=8080 \
    PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8080
ENTRYPOINT ["python", "-m", "xiaobrain"]
CMD ["run"]
