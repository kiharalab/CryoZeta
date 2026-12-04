"""Shared setup for profiling a single CryoZeta prediction."""

import json
from pathlib import Path

import torch
from loguru import logger

from cryozeta.data.infer_data_pipeline import get_inference_dataloader
from cryozeta.runner.inference import InferenceRunner, parse_inference_configs
from cryozeta.utils.paths import resolve_entry_dir, validate_entry_names
from cryozeta.utils.seed import seed_everything


def prepare_prediction():
    configs = parse_inference_configs()
    validate_entry_names(json.loads(Path(configs.input_json_path).read_text()))
    runner = InferenceRunner(configs)
    if runner.device.type != "cuda":
        raise RuntimeError("Memory profiling requires CUDA")

    seed = configs.seeds[0] if configs.seeds else 101
    seed_everything(seed=seed, deterministic=True)
    for batch in get_inference_dataloader(configs=configs):
        data, atom_array, error = batch[0]
        if error:
            logger.warning(f"Skipping entry with featurization error: {error}")
            continue
        entry_dir = resolve_entry_dir(
            configs.dump_dir, data["sample_name"], runner.stage_name
        )
        entry_dir.mkdir(parents=True, exist_ok=True)
        data["input_feature_dict"].update(
            atom_array=atom_array,
            entity_poly_type=data["entity_poly_type"],
            dump_dir=str(entry_dir),
        )
        logger.info(
            f"Profiling {data['sample_name']} with {data['N_token'].item()} tokens, "
            f"{data['N_atom'].item()} atoms, {data['N_msa'].item()} MSA rows, "
            f"and {configs.dtype} trunk precision"
        )
        return runner, data, seed
    raise RuntimeError("No entries could be featurized for profiling")


def print_memory_stats(device, label):
    gib = 1024**3
    print(f"\nCUDA memory ({label})")
    print(f"  Allocated      {torch.cuda.memory_allocated(device) / gib:.3f} GiB")
    print(f"  Reserved       {torch.cuda.memory_reserved(device) / gib:.3f} GiB")
    print(f"  Peak allocated {torch.cuda.max_memory_allocated(device) / gib:.3f} GiB")
    print(f"  Peak reserved  {torch.cuda.max_memory_reserved(device) / gib:.3f} GiB")


def attach_module_ranges(model, make_range, max_depth=4):
    """Annotate module calls with profiler or NVTX ranges."""
    handles = []
    for name, module in model.named_modules():
        if not name or name.count(".") >= max_depth:
            continue
        ranges = []

        def start(module, args, name=name, ranges=ranges):
            scope = make_range(name)
            scope.__enter__()
            ranges.append(scope)

        def stop(module, args, output, ranges=ranges):
            if ranges:
                ranges.pop().__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(start))
        handles.append(module.register_forward_hook(stop, always_call=True))
    return handles
