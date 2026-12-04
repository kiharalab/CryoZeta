#!/usr/bin/env python
"""Profile one CryoZeta prediction with PyTorch Profiler.

Accepts the inference CLI options and an optional --record_history flag for
a memory timeline and an allocator snapshot with allocation stacks. Run via
scripts/run_memory_profile.sh.
"""

import copy
import gc
import sys
from pathlib import Path

import torch
from memory_profile_common import (
    attach_module_ranges,
    prepare_prediction,
    print_memory_stats,
)

from cryozeta.utils.seed import seed_everything


def main():
    record_history = "--record_history" in sys.argv
    if record_history:
        sys.argv.remove("--record_history")

    runner, data, seed = prepare_prediction()
    device = runner.device
    output_dir = Path(runner.dump_dir) / "memory_profile"
    output_dir.mkdir(parents=True, exist_ok=True)

    print_memory_stats(device, "after model load")
    runner.predict(copy.deepcopy(data))
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    seed_everything(seed=seed, deterministic=True)

    hooks = attach_module_ranges(runner.model, torch.profiler.record_function)
    try:
        if record_history:
            torch.cuda.memory._record_memory_history(max_entries=100_000)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            profile_memory=True,
            record_shapes=True,
            with_stack=record_history,
        ) as profiler:
            with torch.profiler.record_function("CryoZeta prediction"):
                prediction = runner.predict(data)
                torch.cuda.synchronize(device)
        if record_history:
            torch.cuda.memory._dump_snapshot(str(output_dir / "memory_snapshot.pickle"))
    finally:
        for hook in hooks:
            hook.remove()
        if record_history:
            torch.cuda.memory._record_memory_history(enabled=None)

    print_memory_stats(device, "after profiled prediction")
    del prediction
    profiler.export_chrome_trace(str(output_dir / "memory_trace.json"))
    if record_history:
        profiler.export_memory_timeline(
            str(output_dir / "memory_timeline.json"), device=str(device)
        )
    else:
        print(
            profiler.key_averages().table(
                sort_by="self_device_memory_usage", row_limit=30
            )
        )


if __name__ == "__main__":
    main()
