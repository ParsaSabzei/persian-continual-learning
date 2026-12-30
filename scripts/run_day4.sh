#!/usr/bin/env bash
set -euo pipefail
for rate in 0 10 20; do
    python -m src.day4 --replay "$rate"
done
