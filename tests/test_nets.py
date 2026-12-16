import torch
from src import nets


def test_spd_is_positive_definite():
    spd = nets.SPD(in_dim=1, n=2, width=16, depth=2, strict=True)
    M = spd(torch.randn(8, 1))
    assert torch.allclose(M, M.mT)  # symmetric
    assert (torch.linalg.eigvalsh(M) > 0).all()  # positive definite


def test_psd_is_positive_definite():
    spd = nets.SPD(in_dim=1, n=2, width=16, depth=2, strict=False)
    M = spd(torch.randn(8, 1))
    assert torch.allclose(M, M.mT)  # symmetric
    assert (torch.linalg.eigvalsh(M) >= 0).all()  # positive semi-definite
