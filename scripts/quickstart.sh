#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${OMNIX_DATA_ROOT:-$ROOT/data/tapvid3d}"
DATASET="pstudio"
START=0
CLIPS=1
MODE="sclr"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-root) DATA_ROOT="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --start) START="$2"; shift 2 ;;
        --clips) CLIPS="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        -h|--help)
            cat <<'EOF'
Usage: scripts/quickstart.sh --data-root PATH [--dataset NAME] [--start N] [--clips N] [--mode sclr|native]

Creates the OmniX environment, downloads its public checkpoint, applies the
pinned SCLR patch, then evaluates the selected TAPVid-3D clips.
EOF
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ ! -d "$DATA_ROOT" ]]; then
    echo "TAPVid-3D directory not found: $DATA_ROOT" >&2
    echo "Pass its location with --data-root PATH." >&2
    exit 2
fi
if [[ "$MODE" != "sclr" && "$MODE" != "native" ]]; then
    echo "--mode must be sclr or native." >&2
    exit 2
fi

bash "$ROOT/setup.sh" omnix
OMNIX_DATA_ROOT="$DATA_ROOT" "$ROOT/run.sh" omnix \
    --mode "$MODE" --dataset "$DATASET" --start "$START" --clips "$CLIPS"
