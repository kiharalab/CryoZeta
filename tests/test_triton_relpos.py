import pytest
import torch

from cryozeta.kernels.triton_relpos import triton
from cryozeta.model.modules.embedders import RelativePositionEncoding

pytestmark = pytest.mark.skipif(
    triton is None or not torch.cuda.is_available(), reason="CUDA Triton is required"
)


@pytest.mark.parametrize("autocast", [False, True])
def test_indexed_relpos_matches_dense_bins(monkeypatch, autocast):
    module = RelativePositionEncoding(r_max=3, s_max=2, c_z=35).eval().cuda()
    module.load_state_dict(module.state_dict(), strict=True)
    features = {
        name: torch.tensor(rows, device="cuda")
        for name, rows in {
            "asym_id": [[0, 0, 0, 0, 1, 2], [7, 7, 7, 8, 8, 8]],
            "residue_index": [[0, 0, 1, 8, 0, 0], [4, 4, 4, 4, 4, 8]],
            "entity_id": [[0, 0, 0, 0, 0, 2], [4, 4, 4, 6, 6, 6]],
            "sym_id": [[0, 0, 0, 0, 8, 0], [3, 3, 3, 1, 1, 1]],
            "token_index": [[0, 9, 2, 3, 4, 5], [10, 12, 13, 10, 18, 20]],
        }.items()
    }
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast),
    ):
        expected = module._forward_reference(features)

        def unexpected_reference(*args, **kwargs):
            pytest.fail("The CUDA caller selected dense relpos")

        monkeypatch.setattr(module, "_forward_reference", unexpected_reference)
        actual = module(features)
    if autocast:
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.0005)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
