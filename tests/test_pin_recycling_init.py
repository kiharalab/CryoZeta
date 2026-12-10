import gc

import pytest
import torch

from cryozeta.model.cryozeta import CryoZeta

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_pin_recycling_init_snapshot_and_release():
    src = torch.randn(4096, 4096, device="cuda")  # 64 MB
    for _ in range(2):  # second call must not hit a double-register error
        host = CryoZeta._pin_recycling_init(src)
        assert host.device.type == "cpu"
        assert host.is_pinned()
        assert torch.equal(host.cuda(), src)
        del host
        gc.collect()
    a = CryoZeta._pin_recycling_init(src)
    b = CryoZeta._pin_recycling_init(src)
    assert torch.equal(a, b)
    del a, b
    gc.collect()
    torch.cuda.synchronize()


def test_pin_recycling_init_view_keeps_storage_pinned():
    src = torch.randn(4096, 4096, device="cuda")
    host = CryoZeta._pin_recycling_init(src)
    view = host[:16]
    del host
    gc.collect()
    assert view.is_pinned()
    assert torch.equal(view.cuda(), src[:16])
    del view
    gc.collect()
    torch.cuda.synchronize()
