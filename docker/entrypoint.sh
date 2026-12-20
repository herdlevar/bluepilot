#!/usr/bin/env bash
set -euo pipefail

# Copy Windows/host bind-mounted SSH key into /root/.ssh with strict 0600 permissions
# (Docker Desktop on Windows exposes bind-mounted files as 0777, which OpenSSH rejects).
mkdir -p /root/.ssh
chmod 700 /root/.ssh
if [ -f /run/maverick_ssh/id_ed25519 ]; then
  cp /run/maverick_ssh/id_ed25519 /root/.ssh/id_ed25519
  chmod 600 /root/.ssh/id_ed25519
fi

exec "$@"
