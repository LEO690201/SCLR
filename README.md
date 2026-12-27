# SCLR: Structure-Constrained Low-Rank Temporal Modeling for Efficient 4D Reconstruction

![arXiv preprint badge](https://img.shields.io/badge/arXiv-preprint-b31b1b.svg)
![Project](https://img.shields.io/badge/Project-Website-35679a.svg)

SCLR is a training-free, plug-and-play inference framework for frozen
feed-forward 4D reconstruction models. It reduces redundant trajectory
decoding over queried pixels and timestamps, and reconstructs motion from
sparse temporal anchors.

The repository contains the OmniX implementation, temporal-anchor transfer
experiments for 4RC and Any4D, and scripts for reproducing the paper's
evaluation protocol. Model weights and datasets are not stored in this
repository.

## Quick start

The primary implementation and one-command inference path target OmniX. The
quickstart creates the environment, checks out the pinned OmniX source,
applies the SCLR trajectory patch, builds the deformable attention operator,
downloads the released checkpoint, and runs the selected TAPVid-3D clips.

```bash
git clone https://github.com/LEO690201/SCLR.git
cd SCLR
bash scripts/quickstart.sh --data-root /path/to/tapvid3d \
  --dataset pstudio --start 0 --clips 1
```

The first run downloads the public model checkpoint and builds OmniX's CUDA
operator. Subsequent runs can call `run.sh` directly.

To run the unmodified OmniX inference path on the same clip:

```bash
OMNIX_DATA_ROOT=/path/to/tapvid3d \
  ./run.sh omnix --mode native --dataset pstudio --start 0 --clips 1
```

The default SCLR profile uses 48 input frames, 32 queries, 12 temporal
anchors, rank 16 for the spatiotemporal module, offset frame rank 24, and
SE(3) temporal reconstruction. Use `--interp lin` to select linear temporal
interpolation for the input-length profile. Results and run metadata are
written under `outputs/`.

## Data layout

Set `OMNIX_DATA_ROOT` to a directory containing the TAPVid-3D `.npz` clips.
The loader recognizes the following dataset names:

| Dataset argument | Relative directory |
|---|---|
| `pstudio` | `pstudio/` |
| `drivetrack` | `drivetrack/` |
| `drivetrack_candidate100_v3` | `drivetrack_candidate100_v3/` |
| `adt_hf` | `adt_hf/adt/` |

Dataset files are intentionally kept outside version control. The `--start`
and `--clips` options select a contiguous range from the sorted clip list.

## Cross-model transfer

The temporal-anchor reconstruction is also provided for 4RC and Any4D. Each
model uses its own environment because their upstream dependency stacks
differ.

```bash
bash setup.sh 4rc
./run.sh 4rc --frame-dir /path/to/clip_frames --checkpoint Luo-Yihang/4RC \
  --frames 30 --cap 30 --anchors 15 --out outputs/4rc_transfer.npz

bash setup.sh any4d
./run.sh any4d --frame-dir /path/to/frame_root \
  --checkpoint checkpoints/Any4D/any4d_4v_combined.pth \
  --out outputs/any4d_transfer.json
```

For TAPVid-3D inputs, export frame directories with:

```bash
OMNIX_DATA_ROOT=/path/to/tapvid3d \
  conda run -n sclr-omnix python fast/export_npz_frames.py \
    --dataset pstudio --n 1 --frames 48 --out data/frames/pstudio
```

The 4RC command expects one clip directory of PNG frames. The Any4D command
expects a root directory containing `clip*` subdirectories, each with PNG
frames. Supply each model's checkpoint path or model identifier explicitly.

## Repository map

```text
SCLR/
├── configs/                 Paper-aligned OmniX profiles
├── demo/                    Optional trajectory visualization utilities
├── fast/
│   ├── dq2.py               TAPVid-3D OmniX evaluation entry point
│   ├── bench.py             Inference and timing helpers
│   ├── omxfast/             OmniX model, data, and metric adapters
│   ├── supp_4rc.py          4RC temporal-anchor transfer
│   ├── supp_any4d.py        Any4D temporal-anchor transfer
│   └── export_npz_frames.py TAPVid-3D frame export
├── patches/                 Pinned OmniX trajectory integration patch
├── scripts/                 One-command setup and patch installer
├── environment.yml          OmniX environment specification
├── setup.sh                 Per-model environment and dependency setup
├── run.sh                   Unified inference entry point
└── scripts/quickstart.sh    OmniX setup followed by inference
```

## Requirements

- Linux with an NVIDIA GPU and a CUDA-compatible PyTorch installation.
- Conda or Miniforge for the setup scripts.
- TAPVid-3D data for quantitative evaluation.
- The model-specific repositories and checkpoints downloaded by `setup.sh`.

OmniX follows its public release environment (Python 3.10, PyTorch 2.4, CUDA
12.4). 4RC and Any4D use separate environments, pinned to their upstream
repositories. A CUDA toolkit and compiler are required to build OmniX's
Deformable DETR operator.

## Citation

