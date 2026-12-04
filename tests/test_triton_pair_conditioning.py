import pytest
import torch

from cryozeta.kernels.relpos_triton import triton
from cryozeta.model.modules.diffusion import DiffusionModule

pytestmark = pytest.mark.skipif(
    triton is None or not torch.cuda.is_available(), reason="CUDA Triton is required"
)


@pytest.mark.parametrize("autocast", [False, True])
def test_diffusion_caller_casts_and_conditions_pairs_in_tiles(monkeypatch, autocast):
    model = (
        DiffusionModule(
            atom_encoder={"n_blocks": 0, "n_heads": 4},
            transformer={"n_blocks": 0, "n_heads": 16},
            atom_decoder={"n_blocks": 0, "n_heads": 4},
            initialization={},
        )
        .eval()
        .cuda()
    )
    conditioning = model.diffusion_conditioning
    model.load_state_dict(model.state_dict(), strict=True)
    tokens = 183  # Crosses the first 32,768-row tile boundary.
    index = torch.arange(tokens, device="cuda")
    features = {
        "asym_id": index // 68,
        "residue_index": index % 68 // 2,
        "entity_id": index // 120,
        "sym_id": index // 68,
        "token_index": index,
    }
    trunk = torch.randn(tokens, tokens, 128, device="cuda", dtype=torch.bfloat16)
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast),
    ):
        for transition in (conditioning.transition_z1, conditioning.transition_z2):
            transition.linear_no_bias.weight.normal_(std=0.03)
        with monkeypatch.context() as patch:
            patch.setattr(
                conditioning.relpe, "forward", conditioning.relpe._forward_reference
            )
            expected = conditioning._pair_conditioning_reference(
                trunk.float(), features, True
            )

        def unexpected_reference(*args, **kwargs):
            pytest.fail("The CUDA caller selected the untiled conditioning reference")

        monkeypatch.setattr(
            conditioning, "_pair_conditioning_reference", unexpected_reference
        )
        monkeypatch.setattr(conditioning.relpe, "forward", unexpected_reference)
        already_cast = model.compute_pair_conditioning(trunk.float(), features, True)
        for transition in (conditioning.transition_z1, conditioning.transition_z2):
            transition.inference_chunk_budget_bytes = 8 * 2**20
            monkeypatch.setattr(transition, "forward", unexpected_reference)
        actual = model.compute_pair_conditioning(
            trunk, features, True, trunk_dtype=torch.float32
        )
    if autocast:
        assert actual.dtype == already_cast.dtype == torch.bfloat16
        for output in (actual, already_cast):
            delta = output.float() - expected.float()
            assert delta.norm() / expected.float().norm() < 0.003
            assert delta.abs().max() <= 0.03125
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=4e-6)
        torch.testing.assert_close(already_cast, expected, rtol=2e-5, atol=4e-6)
