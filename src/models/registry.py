"""Model registry: a spec {"name": ..., "kwargs": {...}} rebuilds any model.

The spec is saved inside every checkpoint, so src/evaluate.py and src/profiling.py can rebuild the
network without the training code's arguments. Models are imported lazily.

Model contract: forward(x) takes float images in [0, 1], shape [B,3,64,64], and returns logits.
Any input normalisation happens INSIDE the model, so checkpoints carry it.
Optional: param_groups() -> [{"params": [...], "lr_scale": float}, ...] for per-group learning rates.
"""
import importlib

_REGISTRY = {
    "m1_classifier": ("src.models.m1_classifiers", "build"),
    "linear_probe": ("src.models.linear_probe", "build"),
    "pretrained_r18": ("src.models.pretrained_ref", "build"),
    # advanced classifiers, random init; kwargs = architecture settings + TRAIN mean/std (see configs/m2/classifiers.yaml)
    "resnet18_64": ("src.models.resnet64", "build"),
    "mobilenetv2_64": ("src.models.mobilenetv2_64", "build"),
    "vit_small_64": ("src.models.vit64", "build"),
}


def build_model(spec: dict, load_init: bool = True):
    """Build a model from a spec.

    load_init=True  : fresh training - load the init weights the spec names (M1 VAE encoder,
                      ImageNet weights). load_init=False : evaluation/profiling - build the bare
                      architecture (no downloads, no init files) and load a checkpoint afterwards.
    """
    name = spec["name"]
    if name not in _REGISTRY:
        raise KeyError(f"unknown model '{name}'; known: {sorted(_REGISTRY)}")
    module, fn = _REGISTRY[name]
    builder = getattr(importlib.import_module(module), fn)
    return builder(load_init=load_init, **dict(spec.get("kwargs", {})))
