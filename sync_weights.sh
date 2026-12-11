#!/usr/bin/env bash
# Keep the browser engine in sync with the backend (source of truth: backend/app).
set -euo pipefail
cd "$(dirname "$0")/.."
cp backend/app/risk_weights.json frontend/risk_weights.json
cp backend/app/hotspots.json frontend/hotspots.json
echo "synced"
