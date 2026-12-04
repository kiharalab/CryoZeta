#!/usr/bin/env python
"""Capture one CryoZeta prediction with Nsight Systems and module NVTX ranges.

Accepts the inference CLI options. Run via scripts/run_memory_profile_nsys.sh.
"""

import copy
import gc

import torch
from memory_profile_common import (
    attach_module_ranges,
    prepare_prediction,
    print_memory_stats,
)

from cryozeta.utils.seed import seed_everything


def main():
    runner, data, seed = prepare_prediction()
    device = runner.device
    print_memory_stats(device, "after model load")

    with torch.cuda.nvtx.range("warmup"):
        runner.predict(copy.deepcopy(data))
        torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    seed_everything(seed=seed, deterministic=True)

    hooks = attach_module_ranges(runner.model, torch.cuda.nvtx.range)
    try:
        with (
            torch.cuda.profiler.profile(),
            torch.cuda.nvtx.range("CryoZeta prediction"),
        ):
            prediction = runner.predict(data)
            torch.cuda.synchronize(device)
    finally:
        for hook in hooks:
            hook.remove()

    print_memory_stats(device, "after profiled prediction")
    del prediction


if __name__ == "__main__":
    main()
