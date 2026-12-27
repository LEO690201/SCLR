#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:-omnix}"
[[ $# -gt 0 ]] && shift

MODE="sclr"
DATASET="pstudio"
START=0
CLIPS=1
FRAMES=48
QUERIES=32
INTERP="geo"
OUT=""
FRAME_DIR=""
CHECKPOINT=""
ANCHORS=15
CAP=30

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --start) START="$2"; shift 2 ;;
        --clips) CLIPS="$2"; shift 2 ;;
        --frames) FRAMES="$2"; shift 2 ;;
        --queries) QUERIES="$2"; shift 2 ;;
        --interp) INTERP="$2"; shift 2 ;;
        --frame-dir) FRAME_DIR="$2"; shift 2 ;;
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --anchors) ANCHORS="$2"; shift 2 ;;
        --cap) CAP="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        -h|--help) echo "Usage: $0 {omnix|4rc|any4d} [options]"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$ROOT/outputs"
if [[ -z "$OUT" ]]; then
    if [[ "$MODEL" == "any4d" ]]; then
        OUT="$ROOT/outputs/any4d_transfer.json"
    else
        OUT="$ROOT/outputs/${MODEL}_${DATASET}_${MODE}.npz"
    fi
fi

case "$MODEL" in
    omnix)
        if [[ "$MODE" != "native" && "$MODE" != "sclr" ]]; then
            echo "OmniX mode must be native or sclr." >&2; exit 2
        fi
        export OMNIX_ROOT="${OMNIX_ROOT:-$ROOT/external/OmniX}"
        export OMNIX_MSDA_OPS="${OMNIX_MSDA_OPS:-$OMNIX_ROOT/dependencies/Deformable_DETR/models/ops}"
        export OMNIX_DATA_ROOT="${OMNIX_DATA_ROOT:-$ROOT/data/tapvid3d}"
        export OMNIX_CKPT="${OMNIX_CKPT:-$OMNIX_ROOT/pretrained_weight/eccv_release.ckpt}"
        export PYTHONPATH="$ROOT/fast/compat:$ROOT/fast${PYTHONPATH:+:$PYTHONPATH}"
        export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
        export DQ_MODE="$([[ "$MODE" == "native" ]] && echo ref || echo stu)"
        export DQ_DS="$DATASET" DQ_START="$START" DQ_N="$CLIPS" DQ_SEQ="$FRAMES" DQ_MQ="$QUERIES" DQ_OUT="$OUT"
        if [[ "$MODE" == "sclr" ]]; then
            unset OMNIX_TRAJ_ANCHOR_MODE OMNIX_TRAJ_ANCHOR_JITTER OMNIX_TRAJ_ANCHOR_MINGAP
            unset OMNIX_TRAJ_COEF_ADAPT OMNIX_TRAJ_DYN_MASK OMNIX_TRAJ_FREEZE_GATE
            unset OMNIX_TRAJ_OP_W OMNIX_TRAJ_SPACE OMNIX_TRAJ_UNSHARP OMNIX_TRAJ_UNSHARP_K
            unset OMNIX_TRAJ_MATRIX_FREE OMNIX_TRAJ_PIXEL_SPARSE OMNIX_TRAJ_SPARSE_OUT
            export DQ_DROP="OMNIX_OFFSET_FRAME_ADAPT,OMNIX_ST_TOPK,OMNIX_OFFSET_SHARED"
            export OMNIX_ST_MEM_STRIDE=64 OMNIX_ST_TARGET_RANK=16
            export OMNIX_OFFSET_FRAME_RANK=24 OMNIX_OFFSET_BF16=1 OMNIX_ST_BF16=1
            export OMNIX_TRAJ_COEF_RANK=12 OMNIX_TRAJ_COEF_CHUNK=8 OMNIX_TRAJ_OP="$INTERP"
            export OMNIX_TRAJ_QUERY_ONLY=1
        else
            unset DQ_DROP OMNIX_ST_MEM_STRIDE OMNIX_ST_TARGET_RANK OMNIX_OFFSET_FRAME_RANK
            unset OMNIX_OFFSET_BF16 OMNIX_ST_BF16 OMNIX_TRAJ_COEF_RANK OMNIX_TRAJ_COEF_CHUNK OMNIX_TRAJ_OP
            unset OMNIX_TRAJ_QUERY_ONLY OMNIX_TRAJ_PIXEL_SPARSE OMNIX_TRAJ_SPARSE_OUT
            unset OMNIX_TRAJ_ANCHOR_MODE OMNIX_TRAJ_ANCHOR_JITTER OMNIX_TRAJ_ANCHOR_MINGAP
            unset OMNIX_TRAJ_COEF_ADAPT OMNIX_TRAJ_DYN_MASK OMNIX_TRAJ_FREEZE_GATE
            unset OMNIX_TRAJ_OP_W OMNIX_TRAJ_SPACE OMNIX_TRAJ_UNSHARP OMNIX_TRAJ_UNSHARP_K
            unset OMNIX_TRAJ_MATRIX_FREE OMNIX_ST_TOPK OMNIX_MSDA_FRAME_CHUNK
            unset OMNIX_OFFSET_FRAME_ADAPT OMNIX_OFFSET_SHARED
        fi
        conda run -n sclr-omnix python "$ROOT/fast/dq2.py"
        ;;
    4rc)
        [[ -n "$FRAME_DIR" && -n "$CHECKPOINT" ]] || { echo "4RC requires --frame-dir and --checkpoint." >&2; exit 2; }
        export FOURC_ROOT="${FOURC_ROOT:-$ROOT/external/4RC}"
        export FOURC_CKPT="$CHECKPOINT"
        conda run -n sclr-4rc python "$ROOT/fast/supp_4rc.py" \
            --frames "$FRAME_DIR" --ckpt "$CHECKPOINT" --total "$FRAMES" \
            --cap "$CAP" --M "$ANCHORS" --out "$OUT"
        ;;
    any4d)
        [[ -n "$FRAME_DIR" && -n "$CHECKPOINT" ]] || { echo "Any4D requires --frame-dir and --checkpoint." >&2; exit 2; }
        export ANY4D_ROOT="${ANY4D_ROOT:-$ROOT/external/Any4D}"
        export ANY4D_CKPT="$CHECKPOINT" SUPP_ROOT="$FRAME_DIR" SCLR_OUTPUT="$OUT"
        conda run -n sclr-any4d python "$ROOT/fast/supp_any4d.py"
        ;;
    *) echo "Model must be omnix, 4rc, or any4d." >&2; exit 2 ;;
esac

