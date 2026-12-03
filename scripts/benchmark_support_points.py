#!/usr/bin/env python3
"""Measure one CryoZeta inference arm with benchmark-only kernel selection."""

import json
import sys
import time
from contextlib import nullcontext

import torch


def decline(*args, **kwargs):
    return None


def disabled(*args, **kwargs):
    return False


def native_pytorch():
    from triton.runtime.jit import JITFunction

    from cryozeta.kernels import (
        inplace_transpose_triton,
        point_residue_attn_triton,
        point_residue_triton,
        transition_triton,
        triattn_triton,
        trimul_triton,
    )
    from cryozeta.model.modules import diffusion, embedders, transformer
    from cryozeta.model.modules.opm import use_triton_opm
    from cryozeta.openfold_local.model.triangular_attention import TriangleAttention

    inplace_transpose_triton.try_transpose_pair_ = disabled
    point_residue_attn_triton.try_pair_biased_msa_attention = decline
    point_residue_triton.try_inter_multiplicative_update = decline
    transition_triton.try_add_relu_transition_residual_ = disabled
    transition_triton.try_fused_transition = decline
    transition_triton.try_relu_transition = decline
    triattn_triton.try_triangle = decline
    trimul_triton.try_trimul = decline
    diffusion.DiffusionConditioning.can_tile_pair_conditioning = disabled
    embedders.relpos_dtype = decline
    transformer.AttentionPairBias._uses_triton = disabled
    TriangleAttention._uses_triton = disabled
    original_run = JITFunction.run

    def reject_project_kernel(function, *args, **kwargs):
        if function.fn.__module__.startswith("cryozeta."):
            raise RuntimeError(f"Project Triton kernel in PyTorch arm: {function.fn}")
        return original_run(function, *args, **kwargs)

    JITFunction.run = reject_project_kernel
    return use_triton_opm(False)


def measure_inference_window():
    from cryozeta.data.infer_data_pipeline import InferenceDataset
    from cryozeta.runner.inference import InferenceRunner

    original_getitem = InferenceDataset.__getitem__
    original_init = InferenceRunner.__init__
    window = {}

    def initialize_runner(runner, *args, **kwargs):
        original_init(runner, *args, **kwargs)
        original_dump = runner.dumper.dump

        def dump(*args, **kwargs):
            result = original_dump(*args, **kwargs)
            torch.cuda.synchronize()
            window["feature_to_export_seconds"] = time.monotonic() - window.pop("start")
            return result

        runner.dumper.dump = dump

    def load_features(dataset, index):
        torch.cuda.synchronize()
        window["start"] = time.monotonic()
        return original_getitem(dataset, index)

    InferenceDataset.__getitem__ = load_features
    InferenceRunner.__init__ = initialize_runner
    return window


def main():
    arm = sys.argv.pop(1)
    if arm not in {"pytorch", "optimized"}:
        raise ValueError(f"Unknown benchmark arm: {arm}")

    from cryozeta.runner.inference import cli

    selection = native_pytorch() if arm == "pytorch" else nullcontext()
    window = measure_inference_window()
    print(
        f"CZ_BENCH_ARM {arm} torch={torch.__version__} cuda={torch.version.cuda} "
        f"capability={torch.cuda.get_device_capability()}",
        flush=True,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        with selection:
            cli()
    finally:
        torch.cuda.synchronize()
        print(
            "CZ_BENCH "
            + json.dumps(
                {
                    "arm": arm,
                    "process_seconds": time.monotonic() - start,
                    "feature_to_export_seconds": window.get(
                        "feature_to_export_seconds"
                    ),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
