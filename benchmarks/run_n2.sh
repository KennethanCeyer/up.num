#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
node benchmarks/peers/run_peers.mjs
