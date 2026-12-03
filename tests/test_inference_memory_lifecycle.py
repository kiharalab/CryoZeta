import os
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cryozeta.configs import parse_configs
from cryozeta.configs.configs_base import configs as base_configs
from cryozeta.configs.configs_data import data_configs
from cryozeta.model.cryozeta import CryoZeta
from cryozeta.model.modules.transformer import AttentionPairBias
from cryozeta.openfold_local.model.outer_product_mean import OuterProductMean
from cryozeta.openfold_local.model.primitives import Attention, _attention
from cryozeta.openfold_local.model.triangular_attention import TriangleAttention
from cryozeta.runner import inference
from cryozeta.runner.inference import InferenceRunner


@pytest.mark.parametrize(
    "override", [None, "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"]
)
def test_allocator_config_precedes_device_discovery(monkeypatch, override):
    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "CUDA_DEVICE_ORDER"):
        monkeypatch.delenv(name, raising=False)
    if override:
        monkeypatch.setenv(override, "expandable_segments:False")

    def device_count():
        key = override or "PYTORCH_CUDA_ALLOC_CONF"
        assert (
            os.environ[key] == f"expandable_segments:{'False' if override else 'True'}"
        )
        if override == "PYTORCH_ALLOC_CONF":
            assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
        assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        return 0

    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", device_count)
    runner = InferenceRunner.__new__(InferenceRunner)
    runner.init_env()
    assert runner.device.type == "cpu"


@pytest.mark.parametrize("confidence", [False, True])
def test_runner_allocates_diffusion_on_cpu(monkeypatch, confidence):
    def model(_):
        result = nn.Module()
        result.use_confidence_head = confidence
        for name in ("diffusion_module", "confidence_head", "distogram_head", "trunk"):
            setattr(result, name, nn.Linear(3, 3))
        return result

    monkeypatch.setattr(inference, "CryoZeta", model)
    runner = InferenceRunner.__new__(InferenceRunner)
    runner.configs = None
    runner.device = torch.device("meta")
    runner.init_model()
    assert runner.model.diffusion_module.weight.device.type == "cpu"
    assert runner.model.trunk.weight.device.type == "meta"
    for head in (runner.model.confidence_head, runner.model.distogram_head):
        assert head.weight.device.type == ("meta" if confidence else "cpu")


@pytest.mark.parametrize(
    "arg_str,expected_triangle,expected_single",
    [
        (" ", False, True),
        ("--infer_setting.use_triton_pair_bias false", False, False),
        ("--infer_setting.use_triton_triangle_pair_bias true", True, True),
    ],
)
def test_triangle_streaming_is_independent_of_single_attention_bias(
    arg_str, expected_triangle, expected_single
):
    configs = parse_configs(
        {**base_configs, "data": data_configs},
        arg_str=arg_str,
        fill_required_with_null=True,
    )
    with torch.device("meta"):
        model = CryoZeta(configs)
    triangle = [m for m in model.modules() if isinstance(m, TriangleAttention)]
    single = [m for m in model.modules() if isinstance(m, AttentionPairBias)]
    assert triangle and single
    assert all(m.use_triton_pair_bias is expected_triangle for m in triangle)
    assert all(m.use_triton_pair_bias is expected_single for m in single)


@pytest.mark.parametrize("tiled", [False, True])
def test_opm_tiling_requires_opt_in(tiled):
    configs = parse_configs(
        {**base_configs, "data": data_configs},
        arg_str="--infer_setting.use_tiled_opm_projection true" if tiled else " ",
        fill_required_with_null=True,
    )
    with torch.device("meta"):
        model = CryoZeta(configs)
    modules = [m for m in model.modules() if isinstance(m, OuterProductMean)]
    assert modules
    assert all(m.use_tiled_projection is tiled for m in modules)
    assert all(m.use_triton_projection for m in modules)


@pytest.mark.parametrize("cycles", [1, 4])
def test_recycling_init_cuda_exact(monkeypatch, cycles):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    model = CryoZeta.__new__(CryoZeta)
    nn.Module.__init__(model)
    model.eval()
    model.configs = SimpleNamespace(
        infer_setting=SimpleNamespace(),
        use_memory_efficient_kernel=False,
        use_lma=False,
        use_affinity=False,
    )
    model.input_embedder = lambda features, **_: (
        features["s"],
        features["pz"],
        features["p"],
    )
    model.template_embedder = SimpleNamespace(n_blocks=0)
    model.msa_module = lambda features, z, s, **_: z
    model.empairformer_stack = lambda s, z, pz, p, **_: (s + 1, z + 2, pz + 3, p + 4)
    model.relative_position_encoding = lambda features: torch.zeros_like(features["z"])
    for name in (
        "sinit",
        "zinit1",
        "zinit2",
        "pzinit",
        "pinit",
        "token_bond",
        "z_cycle",
        "s",
        "pz",
        "p",
    ):
        setattr(model, f"linear_no_bias_{name}", nn.Identity())
    for name in ("z_cycle", "s", "pz", "p"):
        kwargs = {"device": "cuda", "dtype": torch.bfloat16}
        setattr(model, f"layernorm_{name}", nn.LayerNorm(8, **kwargs))
        setattr(model, f"linear_no_bias_{name}", nn.Linear(8, 8, bias=False, **kwargs))

    features = {
        "s": torch.randn(7, 8, device="cuda", dtype=torch.bfloat16),
        "z": torch.empty(7, 7, 8, device="cuda", dtype=torch.bfloat16),
        "pz": torch.randn(3, 7, 8, device="cuda", dtype=torch.bfloat16),
        "p": torch.randn(3, 3, 8, device="cuda", dtype=torch.bfloat16),
        "token_bonds": torch.zeros(7, 7, device="cuda", dtype=torch.bfloat16),
        "pair_mask": None,
    }
    pinned = []
    pin = model._pin_recycling_init

    def capture(tensor):
        host = pin(tensor)
        assert host.is_pinned()
        pinned.append(host.shape)
        return host

    monkeypatch.setattr(model, "_pin_recycling_init", capture)
    with torch.no_grad():
        expected = model.get_empairformer_output(features, cycles)
        actual = model.get_empairformer_output(features, cycles, inplace_safe=True)
    assert all(
        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for a, b in zip(expected, actual, strict=True)
    )
    assert pinned == (
        [features[key].shape for key in ("z", "pz", "p")] if cycles > 1 else []
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_attention_releases_qkv_before_native_output_projection(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    torch.manual_seed(3)
    attention = Attention(16, 16, 16, 4, 4).eval().to(device)
    query = torch.randn(2, 17, 16, device=device)
    key_value = torch.randn(2, 19, 16, device=device)
    refs = []
    prepare = attention._prep_qkv

    def capture(*args, **kwargs):
        projections = prepare(*args, **kwargs)
        refs.extend(weakref.ref(value) for value in projections)
        return projections

    def check_released(*_):
        assert len(refs) == 3 and all(ref() is None for ref in refs)

    with torch.no_grad():
        attention.linear_o.weight.normal_(std=0.1)
        q, k, v = prepare(query, key_value)
        expected = attention._wrap_up(_attention(q, k, v, []).transpose(-2, -3), query)
        monkeypatch.setattr(attention, "_prep_qkv", capture)
        hook = attention.linear_o.register_forward_pre_hook(check_released)
        actual = attention(query, key_value)
        hook.remove()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
