#!/bin/sh

# Get the directory where the script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

rm -rf "$SCRIPT_DIR"/*.keras
rm -rf "$SCRIPT_DIR"/*.png
rm -rf "$SCRIPT_DIR"/*.pkl
rm -rf "$SCRIPT_DIR"/*.txt
rm -rf "$SCRIPT_DIR"/*.csv
