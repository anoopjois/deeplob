import pytest
import torch

from lob.deeplob import DeepLOB, param_table
from lob.train import gather


@pytest.mark.parametrize("c,i", [(16, 32), (32, 64)])
def test_output_shape(c, i):
    m = DeepLOB(c, i)
    out = m(torch.randn(5, 100, 40))
    assert out.shape == (5, 3)
    assert torch.allclose(torch.softmax(out, 1).sum(1), torch.ones(5))


def test_param_counts_paper_config():
    t = param_table(DeepLOB(16, 32))
    c = 16
    conv41 = 4 * c * c + c
    assert t["block1"] == (2 * 1 * c + c) + 2 * conv41
    assert t["block2"] == (2 * c * c + c) + 2 * conv41
    assert t["block3"] == (10 * c * c + c) + 2 * conv41
    assert t["inc3"] == (c * 32 + 32) + (3 * 32 * 32 + 32)
    assert t["inc5"] == (c * 32 + 32) + (5 * 32 * 32 + 32)
    assert t["incp"] == c * 32 + 32
    assert t["lstm"] == 4 * 64 * (96 + 64) + 2 * 4 * 64  # = 41,472 (two bias sets, as CuDNNLSTM)
    assert t["fc"] == 64 * 3 + 3
    # the paper's "about 60,000 parameters" matches the whole model (60,947), not the LSTM alone
    assert abs(t["total"] - 60_000) / 60_000 < 0.02
    assert t["lstm"] < 50_000


def test_gather_windows():
    Z = torch.arange(30.).reshape(10, 3)
    w = gather(Z, torch.tensor([4, 9]), 3)
    assert torch.equal(w[0], Z[2:5]) and torch.equal(w[1], Z[7:10])


def test_overfits_256_samples():
    """Capacity check: memorise 256 random-label samples. Uses standard Adam (lr 1e-3,
    eps 1e-8); the spec optimiser (lr 0.01, eps 1) does not memorise noise within 3000 steps
    (see NOTES.md)."""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    X, y = torch.randn(256, 100, 40).to(dev), torch.randint(0, 3, (256,)).to(dev)
    m = DeepLOB().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(400):
        opt.zero_grad()
        out = m(X)
        loss_fn(out, y).backward()
        opt.step()
        acc = (out.argmax(1) == y).float().mean().item()
        if acc >= 0.99:
            break
    assert acc >= 0.99
