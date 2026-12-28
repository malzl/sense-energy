"""Checks of the gradient products of the size term against gradients written out by hand."""

import pytest

torch = pytest.importorskip("torch")
size_term = pytest.importorskip("size_term")


def test_products_of_a_linear_model():
    """Loss and score are squares of a linear forecast, so every gradient is known."""
    torch.manual_seed(1)
    x = torch.randn(5, 2, 7)  # targets x origins x inputs
    y = torch.randn(5)
    b = torch.randn(7, requires_grad=True)
    root = torch.rand(7) + 0.5

    def losses(i, u):
        e = x[i, u] @ b - y[i]
        return e**2, 3 * e**2

    def grad(loss, again):
        return torch.autograd.grad(loss, b, retain_graph=True)[0]

    out = size_term.products(root, grad, losses, 5, (0, 1))
    for i in range(5):
        g = [2 * (x[i, u] @ b - y[i]).detach() * x[i, u] for u in (0, 1)]
        for t in (0, 1):
            for u in (0, 1):
                assert out[i, t, u] == pytest.approx(float((3 * g[t] * g[u] / root).sum()), rel=1e-4)


def test_weights_without_moments_do_not_move():
    p, q = torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([p, q], lr=0.1)
    (p**2).sum().backward()
    opt.step()
    root = size_term.moments(opt, [p, q])
    assert torch.isinf(root[3:]).all() and torch.allclose(root[:3], torch.full((3,), 2.0))
