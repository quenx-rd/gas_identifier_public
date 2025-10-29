#!/bin/sh

# Get the directory where the script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

rm -rf "$SCRIPT_DIR"/*.h5
rm -rf "$SCRIPT_DIR"/*.pkl
rm -rf "$SCRIPT_DIR"/*.csv
rm -rf "$SCRIPT_DIR"/*.png
