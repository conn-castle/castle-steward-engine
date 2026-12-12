#!/bin/sh
set -eu
INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/castle-steward-engine"
TARGET="$(cd "$INSTALL_DIR/current" && pwd -P)"
exec "$TARGET/venv/bin/python" -P -m castle_steward_engine "$@"
