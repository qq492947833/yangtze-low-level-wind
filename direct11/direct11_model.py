"""Construct the six- or eleven-frame implementation with the same spatial backbone."""
import numpy as np
import torch
from architecture import Model
from direct11_common import PM, ROOT, read

MODEL_KWARGS = dict(
    downnum=4, covnum=2, layer_time=1, baselayer=16,
    cov_kernelsize=3, cov_strides=1, pool_method="maxpooling",
    pool_kernel_size=2, pool_strides=2, ifnormalization="no",
    normalization_method=None, trans_num=1, num_heads=1,
    dim_feedforward=128, trans_dropout_rate=0.0, activate="tanh",
    nlp_activate="relu", da_attention_order="space_first",
    if_bottom_attention_only="yes", if_resnet="yes",
)


DIRECT11_PARAMETERS = 3277125
PM_PARAMETERS = 6553883
PM_KWARGS = dict(MODEL_KWARGS, baselayer=22, dim_feedforward=328)


def construct(history_steps, input_channels, baselayer=16, dim_feedforward=128):
    """Build a CPU network from shapes only, including residual inputs for counting."""
    x_shape = np.empty((1, history_steps, input_channels, 49, 73), dtype=np.float32)
    y_shape = np.empty((1, 9, 49, 73), dtype=np.float32)
    kwargs = dict(MODEL_KWARGS, baselayer=baselayer, dim_feedforward=dim_feedforward)
    return Model(x_shape, y_shape, timestep=history_steps, **kwargs).to(dtype=torch.float32)


def build_model(history_steps=11, input_channels=3, device="cpu"):
    """Build a fresh FP32 Stage 1 network. Caller controls the initialization seed."""
    if history_steps not in (6, 11) or input_channels != 3:
        raise ValueError("Supported Stage 1 input is 6 or 11 frames of 3 surface channels")
    if PM:
        if history_steps != 11:
            raise ValueError("Direct11_PM requires eleven input frames")
        config = read(ROOT / "config/model_config.json")
        if (config["name"] != "Direct11_PM" or config["model_kwargs"] != PM_KWARGS
                or config["parameters"] != PM_PARAMETERS or config["history_steps"] != 11
                or config["baselayer"] != PM_KWARGS["baselayer"]
                or config["dim_feedforward"] != PM_KWARGS["dim_feedforward"]):
            raise ValueError("Run pm_parameters.py with the published architecture")
        model = construct(11, 3, config["baselayer"], config["dim_feedforward"])
        if sum(p.numel() for p in model.parameters()) != PM_PARAMETERS:
            raise ValueError("Direct11_PM parameter count mismatch")
    else:
        model = construct(history_steps, input_channels)
    return model.to(device=device, dtype=torch.float32)


def release_forward_cache(model):
    """Drop references retained by the legacy forward after a microbatch finishes."""
    for name in tuple(model.__dict__):
        if (name.startswith(("model_", "covup", "covdown"))
                or name in ("x", "res_layer")):
            del model.__dict__[name]

