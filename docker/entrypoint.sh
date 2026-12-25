#!/usr/bin/env bash
# Provision a nebius CLI profile from a mounted service-account key, then run
# the given command. Idempotent: only creates the profile once per container.
set -euo pipefail
export PATH="/root/.nebius/bin:$PATH"

SA_FILE="${NEBIUS_SA_CREDENTIALS_FILE:-/secrets/nebius-sa-credentials.json}"

if [ ! -f /root/.nebius/config.yaml ] && [ -f "$SA_FILE" ]; then
  echo "[entrypoint] creating nebius profile 'default' from $SA_FILE"
  nebius profile create default \
    --endpoint api.nebius.cloud \
    --service-account-file "$SA_FILE" \
    --parent-id "${NEBIUS_TENANT_ID:?NEBIUS_TENANT_ID is required to create the profile}" \
    >/dev/null
fi

exec "$@"
