"""FP64 CUDA kernels for sampled and expected updates. PyTorch is the reference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _convolve(a, b, A: tl.constexpr, B: tl.constexpr):
    result = ()
    for k in tl.static_range(A + B - 1):
        s = tl.full(a[0].shape, 0.0, tl.float64)
        for i in tl.static_range(A):
            if 0 <= k - i and k - i < B:
                s = s + a[i] * b[k - i]
        result += (s,)
    return result


@triton.jit
def _correlate(g, x, A: tl.constexpr, B: tl.constexpr):
    result = ()
    for i in tl.static_range(A):
        s = tl.full(x[0].shape, 0.0, tl.float64)
        for j in tl.static_range(B):
            s = s + g[i + j] * x[j]
        result += (s,)
    return result


@triton.jit
def _paths(X, Ids, Y, G, DX, N, BACK: tl.constexpr, BLOCK: tl.constexpr):
    # One lane per path. All three categorical variables have six outcomes.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = row < N
    base = (row // 8) * 84
    ia = base + tl.load(Ids + 3 * (row % 8)) * 6
    ib = base + tl.load(Ids + 3 * (row % 8) + 1) * 6
    ic = base + tl.load(Ids + 3 * (row % 8) + 2) * 6
    a = ()
    b = ()
    c = ()
    for i in tl.static_range(6):
        a += (tl.load(X + ia + i, active, 0.0),)
        b += (tl.load(X + ib + i, active, 0.0),)
        c += (tl.load(X + ic + i, active, 0.0),)
    ab = _convolve(a, b, 6, 6)
    if BACK:
        g = ()
        for i in tl.static_range(16):
            g += (tl.load(G + row * 16 + i, active, 0.0),)
        gab = _correlate(g, c, 11, 6)
        gc = _correlate(g, ab, 6, 11)
        ga = _correlate(gab, b, 6, 6)
        gb = _correlate(gab, a, 6, 6)
        for i in tl.static_range(6):
            tl.store(DX + row * 18 + i, ga[i], active)
            tl.store(DX + row * 18 + 6 + i, gb[i], active)
            tl.store(DX + row * 18 + 12 + i, gc[i], active)
    else:
        y = _convolve(c, ab, 6, 11)
        for i in tl.static_range(16):
            tl.store(Y + row * 16 + i, y[i], active)


class PathPMF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids):
        x = x.contiguous()
        y = x.new_empty(*x.shape[:-2], 8, 16)
        ctx.save_for_backward(x, ids)
        n = y.numel() // 16
        _paths[(triton.cdiv(n, 128),)](x, ids, y, None, None, n, False, 128, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, g):
        x, ids = ctx.saved_tensors
        n = g.numel() // 16
        grad = x.new_empty(*x.shape[:-2], 24, 6)
        _paths[(triton.cdiv(n, 128),)](
            x, ids, None, g.contiguous(), grad, n, True, 128, enable_fp_fusion=False
        )
        return torch.zeros_like(x).index_add_(-2, ids.flatten(), grad), None
