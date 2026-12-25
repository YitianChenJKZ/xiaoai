# Image for xiaobrain only. It installs just what xiaobrain imports, so it stays
# small enough for the cheapest cloud machines.
#   docker build -f deploy/Dockerfile -t xiaobrain .
FROM python:3.13-slim

WORKDIR /app
RUN pip install --no-cache-dir \
    "miservice==3.0.1" \
    "aiohttp>=3.14.4" \
    "pyyaml>=6.0.3" \
    "anthropic>=2.25.0" \
    "openai>=3.76.1"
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
