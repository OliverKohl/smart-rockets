# Self-hosted Azure DevOps agent for long Smart Rockets training runs (runs on OpenShift).
# Build on the cluster:  oc start-build azp-agent --from-dir=deploy/agent --follow
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    TARGETARCH=linux-x64 \
    SDL_VIDEODRIVER=dummy \
    SDL_AUDIODRIVER=dummy \
    UV_LINK_MODE=copy \
    HOME=/azp

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git jq unzip libicu74 libssl3 python3 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --break-system-packages --no-cache-dir uv

WORKDIR /azp
COPY start.sh /azp/start.sh

# OpenShift starts containers with a random UID in group 0: make everything group-writable.
RUN chmod +x /azp/start.sh && chgrp -R 0 /azp && chmod -R g=u /azp

USER 1001
ENTRYPOINT ["/azp/start.sh"]
