import torch
import torch.nn.functional as F

from src.losses import make_class_weights, rdrop_loss, symmetric_kl


def test_class_weights_more_for_rare_class():
    labels = torch.tensor([0] * 100 + [1] * 10 + [2] * 10)
    w = make_class_weights(labels, 3, beta=0.5)
    assert w.shape == (3,)
    assert w[1] > w[0]
    assert abs(float(w.mean()) - 1.0) < 1e-5
    assert torch.allclose(make_class_weights(labels, 3, beta=0.0), torch.ones(3))


def test_symmetric_kl_zero_for_equal_logits():
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    other = torch.tensor([[0.0, 2.0, -1.0], [1.0, 0.0, 0.0]])
    assert abs(float(symmetric_kl(logits, logits))) < 1e-7
    # A constant shift would leave softmax unchanged; use a real permutation.
    assert float(symmetric_kl(logits, other)) > 0


def test_rdrop_loss_reduces_to_ce_when_alpha_zero():
    logits = torch.randn(3, 4, requires_grad=True)
    labels = torch.tensor([0, 2, 1])
    loss = rdrop_loss(logits, None, labels, alpha=0.0)
    expected = F.cross_entropy(logits, labels)
    assert torch.allclose(loss, expected)


def test_rdrop_loss_has_gradient():
    a = torch.randn(3, 4, requires_grad=True)
    b = torch.randn(3, 4, requires_grad=True)
    labels = torch.tensor([0, 2, 1])
    loss = rdrop_loss(a, b, labels, alpha=1.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
