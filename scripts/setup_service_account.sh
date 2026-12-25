#!/usr/bin/env bash
#
# Create a least-privilege Nebius service account for unattended capacity
# polling, generate its authorized-key JSON, and verify it can read the
# Capacity API. The resulting key file is what ships to EC2 — NOT your login.
#
# Prerequisite: an authenticated *user* profile (run `nebius profile create`
# and log in via the browser first). This script runs as that user to create
# the SA and grant it access.
#
# Usage:
#   ./scripts/setup_service_account.sh
# Overridable env vars:
#   SA_NAME     (default: capacity-monitor)
#   GROUP_NAME  (default: viewers; set to 'editors' if capacity read is denied)
#   OUT         (default: ./secrets/nebius-sa-credentials.json)
#   NEBIUS_TENANT_ID / PROJECT_ID  (auto-detected if unset)
set -euo pipefail

export PATH="$HOME/.nebius/bin:$PATH"

SA_NAME="${SA_NAME:-capacity-monitor}"
GROUP_NAME="${GROUP_NAME:-viewers}"
OUT="${OUT:-./secrets/nebius-sa-credentials.json}"
SA_PROFILE="${SA_PROFILE:-capacity-sa}"

# Extract a dotted path (e.g. items.0.metadata.id) from JSON on stdin.
jval() {
  python3 -c "import sys,json,functools as f;o=json.load(sys.stdin);print(f.reduce(lambda a,k:a[int(k)] if k.lstrip('-').isdigit() else a[k], '$1'.split('.'), o))"
}

echo "==> Detecting tenant / project"
TENANT_ID="${NEBIUS_TENANT_ID:-$(nebius iam tenant list --format json | jval 'items.0.metadata.id')}"
PROJECT_ID="${PROJECT_ID:-$(nebius iam project list --parent-id "$TENANT_ID" --format json | jval 'items.0.metadata.id')}"
echo "    tenant  = $TENANT_ID"
echo "    project = $PROJECT_ID"

echo "==> Ensuring service account '$SA_NAME'"
SA_ID="$(nebius iam service-account get-by-name --name "$SA_NAME" --parent-id "$PROJECT_ID" --format json 2>/dev/null | jval 'metadata.id' 2>/dev/null || true)"
if [ -z "${SA_ID:-}" ]; then
  SA_ID="$(nebius iam service-account create --parent-id "$PROJECT_ID" --name "$SA_NAME" --format json | jval 'metadata.id')"
  echo "    created SA = $SA_ID"
else
  echo "    reusing SA = $SA_ID"
fi

echo "==> Granting read access via tenant '$GROUP_NAME' group"
GROUP_ID="$(nebius iam group get-by-name --name "$GROUP_NAME" --parent-id "$TENANT_ID" --format json | jval 'metadata.id')"
nebius iam group-membership create --parent-id "$GROUP_ID" --member-id "$SA_ID" 2>/dev/null \
  && echo "    added to group" \
  || echo "    (membership already exists)"

echo "==> Generating authorized key -> $OUT"
mkdir -p "$(dirname "$OUT")"
nebius iam auth-public-key generate \
  --parent-id "$PROJECT_ID" \
  --service-account-id "$SA_ID" \
  --output "$OUT"
chmod 600 "$OUT"

echo "==> Verifying capacity read as the service account"
nebius profile create "$SA_PROFILE" \
  --endpoint api.nebius.cloud \
  --service-account-file "$OUT" \
  --parent-id "$TENANT_ID" >/dev/null
COUNT="$(nebius capacity resource-advice list --parent-id "$TENANT_ID" --profile "$SA_PROFILE" --format json | jval 'items.0.metadata.parent_id' >/dev/null 2>&1 && echo ok || echo fail)"
if [ "$COUNT" != "ok" ]; then
  echo "!! Capacity read FAILED with group '$GROUP_NAME'."
  echo "   Re-run with more access:  GROUP_NAME=editors $0"
  exit 1
fi

echo
echo "SUCCESS. Service account is ready."
echo "  Key file : $OUT"
echo "  Profile  : $SA_PROFILE   (add NEBIUS_PROFILE=$SA_PROFILE to .env if you use profiles)"
echo "  For EC2  : ship $OUT to the box under ./secrets and mount ~/.nebius, or use the key directly."
