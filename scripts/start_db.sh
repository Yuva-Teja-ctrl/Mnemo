#!/usr/bin/env bash
# Starts the Postgres + pgvector container in detached mode.
set -e

NAME=mnemo_db

docker rm -f "$NAME" >/dev/null 2>&1 || true

docker run -d \
  --name "$NAME" \
  --network host \
  -e POSTGRES_USER=mnemo \
  -e POSTGRES_PASSWORD=mnemo \
  -e POSTGRES_DB=mnemo \
  pgvector/pgvector:pg16 >/dev/null

echo "Container launched. Waiting for readiness..."
for i in $(seq 1 30); do
  if docker exec "$NAME" pg_isready -U mnemo >/dev/null 2>&1; then
    echo "READY after ${i}s"
    exit 0
  fi
  sleep 1
done
echo "TIMED OUT waiting for db"
exit 1
