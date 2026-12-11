"""Profile model parameters and forward FLOPs on the common 128-pixel inputs."""
import argparse
from importlib import import_module
import json

import torch
from torch.utils.flop_counter import FlopCounterMode


BASELINES = ("pan_mamba", "mmmamba", "fame_net", "msddn")
PARAM_BUDGET = 1_500_000
FLOPS_BUDGET = 35_000_000_000  # 35 GFLOPs reference ceiling on 128x128 FP32 batch=1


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

    def count_fused_mmmamba(module, args):
        # Projections, depthwise conv2d, and einsums are visible to FlopCounterMode.
        # Add the fused CUDA selective_scan_fn work (K=4 directions, interleaved L=2*H*W).
        nonlocal fused_flops
        batch, _, height, width = args[0].shape
        length = height * width * 2
        directions = 4
        channels = module.d_inner
        states = module.d_state
        flop_per_element = 7 * states + 2
        fused_flops += batch * directions * channels * length * flop_per_element

    # The supplied Mamba implementations use CUDA-only fused scan kernels.
    handles = [
        module.register_forward_pre_hook(count_fused_mamba)
        for module in model.modules()
        if module.__class__.__module__ == "mamba_ssm.modules.mamba_simple"
        and module.__class__.__name__ == "Mamba"
        and module.use_fast_path
        and module.bimamba_type in (None, "v2", "v3")
    ]
    handles.extend(
        module.register_forward_pre_hook(count_fused_mmmamba)
        for module in model.modules()
        if module.__class__.__module__.endswith(".mmmamba")
        and module.__class__.__name__ == "Attention"
        and hasattr(module, "selective_scan")
    )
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
    total_flops = tensor_flops + fused_flops
    return {
        "model": name,
        "parameters": parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameter_elements": parameters - trainable_parameters,
        "within_param_budget": parameters < PARAM_BUDGET,
        "flops_estimate": total_flops,
        "gflops_estimate": round(total_flops / 1e9, 3),
        "within_flops_budget": total_flops <= FLOPS_BUDGET,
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
