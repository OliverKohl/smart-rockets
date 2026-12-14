#!/usr/bin/env bash
# Registers an Azure Pipelines agent in a pool, runs jobs and deregisters on shutdown.
# Required environment: AZP_URL (organisation URL), AZP_POOL (pool name), AZP_TOKEN (PAT, from a Secret).
set -euo pipefail

: "${AZP_URL:?AZP_URL is required}"
: "${AZP_POOL:?AZP_POOL is required}"
: "${AZP_TOKEN:?AZP_TOKEN is required}"
AZP_AGENT_NAME="${AZP_AGENT_NAME:-$(hostname)}"
AZP_WORK="${AZP_WORK:-/azp/_work}"

cleanup() {
  if [ -e ./config.sh ]; then
    echo "Deregistering agent ${AZP_AGENT_NAME} ..."
    ./config.sh remove --unattended --auth PAT --token "${AZP_TOKEN}" || true
  fi
}
trap 'cleanup; exit 0' SIGINT SIGTERM

mkdir -p /azp/agent && cd /azp/agent

echo "Looking up the latest agent package ..."
package_url="$(curl -fsSL -u ":${AZP_TOKEN}" \
  "${AZP_URL}/_apis/distributedtask/packages/agent?platform=linux-x64&top=1" \
  | jq -r '.value[0].downloadUrl')"
curl -fsSL "${package_url}" | tar -xz

echo "Configuring agent ${AZP_AGENT_NAME} in pool ${AZP_POOL} ..."
./config.sh --unattended \
  --agent "${AZP_AGENT_NAME}" \
  --url "${AZP_URL}" \
  --auth PAT --token "${AZP_TOKEN}" \
  --pool "${AZP_POOL}" \
  --work "${AZP_WORK}" \
  --replace --acceptTeeEula

# Never leak the token into the jobs' environment.
unset AZP_TOKEN
export AGENT_ALLOW_RUNASROOT=0

./run.sh "$@" &
wait $!
