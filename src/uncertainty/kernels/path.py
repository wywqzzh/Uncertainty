"""用 Triton 计算八条路径的总价值分布及其梯度，对应 models.belief.path_distribution。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _convolve(a, b, A: tl.constexpr, B: tl.constexpr):
    # 离散卷积将两种取值索引之和为 k 的联合概率累加到第 k 项。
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
    # 卷积对第一个输入的梯度为 Σⱼ g[i+j]·x[j]，其中 x 为另一个输入。
    result = ()
    for i in tl.static_range(A):
        s = tl.full(x[0].shape, 0.0, tl.float64)
        for j in tl.static_range(B):
            s = s + g[i + j] * x[j]
        result += (s,)
    return result


@triton.jit
def _paths(X, Ids, Y, G, DX, N, BACK: tl.constexpr, BLOCK: tl.constexpr):
    # 每个并行位置处理一条路径。每个状态有 8 条路径，共用 14×6=84 个节点概率。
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
    # 前两层卷积得到 11 档，再与第三层卷积得到 16 档。反向传播沿相反顺序拆分梯度。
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
    """把末两维 (14, 6) 变为 (8, 16)。保留前面的批次、状态或感知链维度。"""

    @staticmethod
    def forward(ctx, x, ids):
        """按固定的三节点路径索引读取信念，输出总价值 3～18 的概率。"""
        x = x.contiguous()
        y = x.new_empty(*x.shape[:-2], 8, 16)
        ctx.save_for_backward(x, ids)
        n = y.numel() // 16
        _paths[(triton.cdiv(n, 128),)](x, ids, y, None, None, n, False, 128, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, g):
        """先分别计算 8×3 个路径位置的梯度，再把共享节点从各路径收到的梯度相加。"""
        x, ids = ctx.saved_tensors
        n = g.numel() // 16
        grad = x.new_empty(*x.shape[:-2], 24, 6)
        _paths[(triton.cdiv(n, 128),)](
            x, ids, None, g.contiguous(), grad, n, True, 128, enable_fp_fusion=False
        )
        return torch.zeros_like(x).index_add_(-2, ids.flatten(), grad), None
