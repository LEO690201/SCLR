#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:-omnix}"
OMNIX_COMMIT="5c6c8928f85552d78bb80cd8b9bbc36f7b4987db"

if ! command -v conda >/dev/null 2>&1; then
    echo "Conda is required. Install Miniconda or Miniforge, then rerun this script." >&2
    exit 2
fi

clone_at_commit() {
    local url="$1" target="$2" commit="$3"
    if [[ ! -d "$target/.git" ]]; then
        mkdir -p "$(dirname "$target")"
        git clone --filter=blob:none --no-checkout "$url" "$target"
    fi
    git -C "$target" fetch --depth 1 origin "$commit"
    git -C "$target" checkout --detach "$commit"
}

setup_omnix() {
    local model_root="$ROOT/external/OmniX"
    clone_at_commit https://github.com/yanqinJiang/OmniX.git "$model_root" "$OMNIX_COMMIT"
    conda env create -f "$ROOT/environment.yml" || conda env update -f "$ROOT/environment.yml"
    conda run -n sclr-omnix python -m pip install --upgrade pip
    conda run -n sclr-omnix python -m pip install -r "$model_root/requirements.txt"
    conda run -n sclr-omnix bash "$model_root/dependencies/Deformable_DETR/models/ops/make.sh"
    OMNIX_ROOT="$model_root" "$ROOT/scripts/apply_omnix_patch.sh"
    conda run -n sclr-omnix python -c 'from huggingface_hub import hf_hub_download; hf_hub_download("yanqinJiang/omnix", "eccv_release.ckpt", local_dir="'"$model_root"'/pretrained_weight")'
    echo "OmniX is prepared. Set OMNIX_DATA_ROOT to TAPVid-3D and run:"
    echo "  OMNIX_DATA_ROOT=/path/to/tapvid3d ./run.sh omnix --mode sclr --dataset pstudio --start 0 --clips 1"
}

setup_4rc() {
    local model_root="$ROOT/external/4RC"
    clone_at_commit https://github.com/Luo-Yihang/4RC.git "$model_root" "a08ca0a5394c7c5f6a2a3423223cb98f85f84e6a"
    conda create -y -n sclr-4rc python=3.11 cmake=3.14.0
    conda run -n sclr-4rc python -m pip install --upgrade pip
    conda run -n sclr-4rc python -m pip install torch torchvision --index-url "${SCLR_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
    conda run -n sclr-4rc python -m pip install -r "$model_root/requirements.txt"
    conda run -n sclr-4rc python -m pip install -e "$model_root"
}

setup_any4d() {
    local model_root="$ROOT/external/Any4D"
    clone_at_commit https://github.com/Any-4D/Any4D.git "$model_root" "aa9f1b0d7ecdf44a6ef8cef93387be0093bdd497"
    conda create -y -n sclr-any4d python=3.12
    conda run -n sclr-any4d python -m pip install --upgrade pip
    conda run -n sclr-any4d python -m pip install -e "$model_root"
    conda run -n sclr-any4d python -m pip install "huggingface_hub[torch]"
    mkdir -p "$ROOT/checkpoints/Any4D"
    conda run -n sclr-any4d python -c 'from huggingface_hub import hf_hub_download; hf_hub_download("airlabshare/any4d-checkpoint", "any4d_4v_combined.pth", local_dir="'"$ROOT"'/checkpoints/Any4D")'
}

case "$MODEL" in
    omnix) setup_omnix ;;
    4rc) setup_4rc ;;
    any4d) setup_any4d ;;
    all) setup_omnix; setup_4rc; setup_any4d ;;
    *) echo "Usage: $0 {omnix|4rc|any4d|all}" >&2; exit 2 ;;
esac

