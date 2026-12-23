#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
exec /home/paddleocr/layout-venv/bin/python "$root/layout_entry.py" "$@"
