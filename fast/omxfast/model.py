"""OmniX release model construction.

Everything is driven by the *official* hydra configs so that the architecture
(backbone `vitg` with ``alt_start=13``, ST ``embed_dim=512``/``num_block=8``,
... ) is bit-for-bit the released one.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import torch


def omnix_root() -> Path:
    package_root = Path(__file__).resolve().parents[2]
    root = os.environ.get("OMNIX_ROOT", str(package_root / "external" / "OmniX"))
    return Path(root).resolve()


def prepare_import_path(root: Path | None = None) -> Path:
    """Inject the OmniX package roots into ``sys.path``.

    The order matters: ``dependencies/Deformable_DETR`` must precede
    ``src/`` because the release code imports the bare top-level name
    ``models.ops.functions.ms_deform_attn_func`` and ``src/models`` would
    otherwise shadow it.  Duplicated entries are removed first so that a
    caller-provided ``PYTHONPATH`` cannot reorder the resolution.
    """
    root = Path(root) if root is not None else omnix_root()
    os.environ["PROJECT_ROOT"] = str(root)
    order = [
        root,
        root / "dependencies" / "Deformable_DETR",
        root / "src",
        root / "dependencies" / "Deformable_DETR" / "models" / "ops",
    ]
    order_s = [str(p) for p in order]
    sys.path[:] = [p for p in sys.path if p not in order_s]
    sys.path[0:0] = order_s
    return root


@contextmanager
def composed_config(experiment: str = "release_train", overrides: list[str] | None = None):
    """Compose the OmniX hydra config without letting hydra change the cwd."""
    root = prepare_import_path()
    import os as _osx; experiment = _osx.environ.get("OMNIX_EXPERIMENT") or experiment
    from hydra import compose, initialize_config_dir

    ov = [f"+experiment={experiment}", "hydra.run.dir=.", "hydra/job_logging=disabled"]
    ov += list(overrides or [])
    cwd = os.getcwd()
    try:
        os.chdir(root)
        with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
            cfg = compose(config_name="train.yaml", overrides=ov)
    finally:
        os.chdir(cwd)
    yield cfg


def build_model(
    cfg,
    checkpoint: str | Path | None = None,
    device: str | torch.device = "cuda",
    eval_mode: bool = True,
):
    """Instantiate ``cfg.model`` and load the release checkpoint."""
    from hydra.utils import instantiate

    root = omnix_root()
    if checkpoint is None:
        checkpoint = os.environ.get("OMNIX_CKPT") or (root / "pretrained_weight" / "eccv_release.ckpt")
    checkpoint = Path(checkpoint)

    model = instantiate(cfg.model)
    model.pretrained = str(checkpoint)
    model._load_pretrained_weights()
    model = model.to(torch.device(device))
    if eval_mode:
        model = model.eval()
    # 推理期优化(环境变量控制, 默认关)
    try:
        from omxfast.merge_attn import apply_global_merge as _agm
        from omxfast.merge_attn import apply_backbone_depth_prune as _prune
        from omxfast.merge_attn import apply_backbone_mlp_prune as _mlpprune
        from omxfast.merge_attn import load_distill_proj as _dproj
        from omxfast.dpt_fast import apply_dpt_skip_dead_aux as _dptfast

        bb = model.net.backbone.pretrained
        _agm(bb)
        _prune(bb)
        _mlpprune(bb)
        from omxfast.merge_attn import apply_ffn_first_order as _fofn
        _fofn(bb)
        _dproj(bb)
        _dptfast(model)
    except Exception as e:  # noqa: BLE001
        print(f"[model] backbone 推理期优化未应用: {e}")
    return model


def release_model(device: str | torch.device = "cuda", experiment: str = "release_train", overrides=None):
    """Convenience: compose the release config and build the model in one step."""
    with composed_config(experiment, overrides) as cfg:
        model = build_model(cfg, device=device)
    return model


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
