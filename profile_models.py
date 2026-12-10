"""Profile model parameters and forward FLOPs on the common 128-pixel inputs."""
import argparse
from importlib import import_module
import json

import torch
from torch.utils.flop_counter import FlopCounterMode


BASELINES = (
    "conv_baseline", "panmamba_wavelet_injection", "waveu_baseline", "plain_conv_u",
    "pan_mamba", "faformer", "faformer_small", "fame_net",
)


def profile(name, device):
    torch.manual_seed(123)
    model = import_module(f"models.{name}").build().to(device).eval()
    inputs = tuple(torch.rand(shape, device=device) for shape in (
        (1, 4, 32, 32), (1, 4, 128, 128), (1, 1, 128, 128),
    ))
    fused_flops = 0

    def count_fused_mamba(module, args):
        # Matmuls in the fused Python wrappers are visible to FlopCounterMode.
        # Add short depthwise convolution and sequential real-valued scan work.
        nonlocal fused_flops
        batch, length, _ = args[0].shape
        states = module.A_log.shape[-1]
        channels = module.d_inner
        directions = 2 if module.bimamba_type in ("v2", "v3") else 1
        flop_per_element = 2 * module.d_conv + 7 * states + 3
        fused_flops += batch * length * channels * directions * flop_per_element

    # The supplied Mamba implementation uses CUDA-only fused kernels.
    handles = [
        module.register_forward_pre_hook(count_fused_mamba)
        for module in model.modules()
        if module.__class__.__module__ == "mamba_ssm.modules.mamba_simple"
        and module.__class__.__name__ == "Mamba"
        and module.use_fast_path
        and module.bimamba_type in (None, "v2", "v3")
    ]
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            output = model(*inputs)
    finally:
        for handle in handles:
            handle.remove()
    if output.shape != inputs[1].shape or not torch.isfinite(output).all():
        raise ValueError(f"{name} did not produce a finite 4-band 128×128 output")
    parameters = sum(param.numel() for param in model.parameters())
    trainable_parameters = sum(param.numel() for param in model.parameters() if param.requires_grad)
    tensor_flops = counter.get_total_flops()
    return {
        "model": name,
        "parameters": parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameter_elements": parameters - trainable_parameters,
        "flops_estimate": tensor_flops + fused_flops,
        "aten_flops": tensor_flops,
        "fused_mamba_flops_estimate": fused_flops,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=list(BASELINES))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for name in args.models:
        print(json.dumps(profile(name, args.device)), flush=True)


if __name__ == "__main__":
    main()
