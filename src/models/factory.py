"""Builds any of the 3 models x 2 architectures and splits its parameters
into backbone / new-head groups (each group gets its own learning rate)."""
import torch

from ..labels import N_EVENTS, N_SCENES

MODELS = ("PANNs", "PaSST", "BEATs")
NATIVE_SAMPLE_RATES = {"PANNs": 16000, "PaSST": 32000, "BEATs": 16000}


def _load_checkpoint(path, name):
    if path is None:
        raise ValueError(f"{name} needs a pretrained checkpoint: pass --checkpoint (see pretrained/README.md)")
    return torch.load(path, map_location="cpu", weights_only=False)


def build_model(model_name, architecture, checkpoint=None):
    """Returns (model, backbone_params, head_params)."""
    if model_name == "PANNs":
        from .panns import Cnn14_16k_Multitask
        model = Cnn14_16k_Multitask(N_EVENTS, N_SCENES, architecture)
        ckpt = _load_checkpoint(checkpoint, model_name)
        model.load_state_dict(ckpt["model"], strict=False)
        head_params = list(model.head.parameters())

    elif model_name == "BEATs":
        from .beats import BEATsConfig, BEATsMultitask
        ckpt = _load_checkpoint(checkpoint, model_name)
        model = BEATsMultitask(BEATsConfig(ckpt["cfg"]), N_EVENTS, N_SCENES, architecture)
        model.load_state_dict(ckpt["model"], strict=False)
        head_params = list(model.head.parameters())

    elif model_name == "PaSST":
        from .passt import PaSSTMultitask
        model = PaSSTMultitask(N_EVENTS, N_SCENES, architecture)  # weights downloaded by hear21passt
        head_params = model.head_parameters()

    else:
        raise ValueError(f"model_name must be one of {MODELS}")

    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return model, backbone_params, head_params
