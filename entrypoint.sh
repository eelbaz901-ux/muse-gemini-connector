#!/usr/bin/env sh
set -e

# Restore the sqlite state (OAuth clients/tokens, usage) from a private dataset repo,
# because a free Space's disk is wiped on every restart.
python /app/persist.py restore || true

# Keep a recent copy off-box so a restart does not break the Muse connection.
( while true; do sleep 60; python /app/persist.py backup || true; done ) &

exec muse-connector --transport http
