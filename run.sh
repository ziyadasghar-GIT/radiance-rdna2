#!/usr/bin/env bash
# Start/stop Radiance (RDNA2 build) on the RX 6700 XT, serving Qwen3.5-9B IQ8R on 127.0.0.1:8000.
# Holds ~9.4 GiB of the card's 12 GiB while up -- stop it before Z-Image / Chatterbox GPU jobs.
#   run.sh start | stop | status | logs
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-status}" in
  start)
    docker rm -f radiance-r2d >/dev/null 2>&1 || true
    docker run -d --name radiance-r2d --device /dev/kfd --device /dev/dri \
      --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
      --security-opt seccomp=unconfined -p 127.0.0.1:8000:8000 \
      -v "$HOME/models/rad:/models:ro" -v "$PWD:/data" \
      radiance-r2d:2.10.1 --config /data/r2d.yaml >/dev/null
    for _ in $(seq 60); do curl -sf localhost:8000/v1/models >/dev/null && { echo "radiance up"; exit 0; }; sleep 2; done
    echo "radiance did not come up; see: $0 logs" >&2; exit 1 ;;
  stop)   docker rm -f radiance-r2d >/dev/null 2>&1 && echo "radiance stopped" || echo "not running" ;;
  status) docker ps --filter name=radiance-r2d --format '{{.Names}} {{.Status}}' ;;
  logs)   docker logs --tail 50 radiance-r2d ;;
esac
