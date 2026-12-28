"""Bounds and an exact two-row update for squared corrections along a chain."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def _compile():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "pairs.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "pairs.cpp"),
                str(HERE / "prices.cpp"),
                "-o",
                path,
            ],
            check=True,
        )
        return ctypes.CDLL(path)


_lib = _compile()
_arr = np.ctypeslib.ndpointer(np.float64, ndim=3, flags="C_CONTIGUOUS")
_int = ctypes.c_int
_lib.swap_pairs.argtypes = [_int, _int, _int, ctypes.c_double, _int, _arr, _arr]
_lib.swap_pairs.restype = None
_lib.pricebounds.argtypes = [
    _int,
    _int,
    _int,
    ctypes.c_double,
    _int,
    _arr,
    _arr,
    np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS"),
]
_lib.pricebounds.restype = None


def prices(x, q, lam=4.0, sweeps=4):
    assert x.shape == q.shape and x.ndim == 3 and min(x.shape) > 0
    assert np.isfinite(x).all() and np.isfinite(q).all() and lam > 0 and sweeps > 0
    z = np.empty((len(x), sweeps), np.float64)
    _lib.pricebounds(
        *x.shape,
        lam,
        sweeps,
        np.ascontiguousarray(x, dtype=float),
        np.ascontiguousarray(q, dtype=float),
        z,
    )
    return z


def pairwise(x, y, lam=4.0, sweeps=1):
    """Contiguous inputs in batch, ensemble, time order. Revisit all row pairs."""
    assert x.shape == y.shape and x.ndim == 3 and min(x.shape) > 0
    assert np.isfinite(x).all() and np.isfinite(y).all() and lam >= 0 and sweeps >= 0
    x = np.ascontiguousarray(x, dtype=np.float64)
    out = np.array(y, dtype=np.float64, order="C", copy=True)
    _lib.swap_pairs(*x.shape, lam, sweeps, x, out)
    np.testing.assert_array_equal(np.sort(out, axis=1), np.sort(y, axis=1))
    return out


def norm2(a):
    return np.einsum("bij,bij->b", a, a)


def objective(x, y, lam=4.0):
    return norm2(y - x) + lam * norm2(np.diff(y - x, axis=-1))


def lower(x, q, start, lam=4.0, checkpoints=(0, 8, 64)):
    """Exact-arithmetic lower bounds for the discrete problem via dual tangents.

    Uses Frank-Wolfe with exact line search in the product of column permutahedra.
    The squared displacement term stays linear under mixing of permutations.
    No feasibility claim is made for fractional iterates. Return the best bound
    found so far, calculated in float64 without rigorous rounding intervals.
    """
    assert x.shape == q.shape == start.shape and lam > 0
    np.testing.assert_array_equal(np.sort(start, axis=1), q)
    # Transpose so that each sorted column is contiguous.
    x = np.ascontiguousarray(x.transpose(0, 2, 1))
    q = np.ascontiguousarray(q.transpose(0, 2, 1))
    c = np.ascontiguousarray(start.transpose(0, 2, 1)) - x
    rows = np.broadcast_to(np.arange(x.shape[-1]), x.shape)
    order = np.empty(x.shape, np.int64)
    np.put_along_axis(order, x.argsort(-1), rows, axis=-1)
    lb = norm2(np.take_along_axis(q, order, axis=-1) - x)
    ans = {0: lb.copy()}
    # A = mean unary cost of mixing all previous assignments, U = mean increments.
    A = norm2(c)
    U = np.diff(c, axis=1)
    for k in range(1, max(checkpoints) + 1):
        centres = x.copy()
        centres[:, 1:] -= lam * U
        centres[:, :-1] += lam * U
        np.put_along_axis(order, centres.argsort(-1), rows, axis=-1)
        s = np.take_along_axis(q, order, axis=-1) - x
        a = norm2(s)
        step = np.diff(s, axis=1) - U
        val = A + lam * norm2(U)
        gap = (A - a) - 2 * lam * np.einsum("bij,bij->b", U, step)
        lb = np.maximum(lb, val - gap)
        denom = 2 * lam * norm2(step)
        eta = np.divide(gap, denom, where=denom > 0, out=np.ones_like(A)).clip(0, 1)
        A += eta * (a - A)
        U += eta[:, None, None] * step
        if k in checkpoints:
            ans[k] = lb.copy()
    return ans
