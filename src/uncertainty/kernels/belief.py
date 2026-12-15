"""FP64 CUDA kernels for sampled and expected updates. PyTorch is the reference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _filter(
    Y,
    Prior,
    R,
    Active,
    X,
    G,
    DY,
    DR,
    W,
    DW,
    N,
    T,
    K14: tl.constexpr,
    BACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Rows index trial x chain x node. Carry posterior (or adjoint) across time.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 8)
    mask = (row[:, None] < N) & (col[None, :] < 6)
    trial = row // K14
    off = 6 * (trial * T * K14 + row % K14)[:, None] + col[None, :]
    r = tl.load(R)
    prior = tl.load(Prior + col, col < 6, 0.0)[None, :]
    b = tl.full((BLOCK, 8), 0.0, tl.float64)
    if not BACK:
        b = b + prior
    dr = tl.full((BLOCK, 8), 0.0, tl.float64)
    for step in range(T):
        if BACK:
            t = T - 1 - step
        else:
            t = step
        ix = off + t * K14 * 6
        valid = tl.load(Active + trial * T + t, row < N, 0).to(tl.int1)[:, None]
        y = tl.load(Y + ix, mask, 0.0)
        if BACK:
            prev = tl.load(X + ix - K14 * 6, mask & (t > 0), 0.0)
            prev = tl.where(t > 0, prev, prior)
        else:
            prev = b
        p = r * prev + (1.0 - r) * prior
        if W is not None:
            # Exactly sum over all six observations for the single expected state.
            wi = (trial * T + t) * K14 + row % K14
            w = tl.load(W + wi, row < N, 0.0)[:, None]
            noise = (1.0 - w) / 6.0
            denom = noise + w * p
            safe = tl.where(denom == 0.0, 1.0, denom)
            ratio = y / safe
            ratio_sum = tl.sum(ratio, axis=1)[:, None]
            multiplier = noise * ratio_sum + w * ratio
        else:
            multiplier = y
        raw = p * multiplier
        z = tl.sum(raw, axis=1)[:, None]
        if BACK:
            g = b + tl.load(G + ix, mask, 0.0)
            # Differentiate raw / sum(raw); padding passes its adjoint through unchanged.
            d = g / z - tl.sum(g * (raw / z) / z, axis=1)[:, None]
            d = tl.where(valid, d, 0.0)
            dm = d * p
            dp = d * multiplier
            if W is not None:
                # W enters both the kernel and the denominator. The likelihood
                # contribution flows separately via DY to the PyTorch graph.
                dm_sum = tl.sum(dm, axis=1)[:, None]
                dy = (noise * dm_sum + w * dm) / safe
                dd = tl.where(denom == 0.0, 0.0, -dy * ratio)
                dp += dd * w
                dw = tl.sum(dm * ratio + dd * p, axis=1)
                dn = tl.sum(dm * ratio_sum + dd, axis=1)
                tl.store(DW + wi, dw - dn / 6.0, row < N)
            else:
                dy = dm
            tl.store(DY + ix, dy, mask)
            dr += dp * (prev - prior)
            b = tl.where(valid, r * dp, g)
        else:
            b = tl.where(valid, raw / z, prev)
            tl.store(X + ix, b, mask)
    if BACK:
        tl.store(DR + row, tl.sum(dr, axis=1), row < N)


class BeliefRecursion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, prior, r, active, w):
        y = y.contiguous()
        active = active.contiguous()
        x = torch.empty_like(y)
        n, t, k, j, _ = y.shape
        if w is not None:
            assert k == 1 and w.numel() == n * t * j
            w = w.contiguous()
        ctx.save_for_backward(y, prior, r, active, x, w)
        _filter[(triton.cdiv(n * k * j, 16),)](
            y,
            prior,
            r,
            active,
            x,
            None,
            None,
            None,
            w,
            None,
            n * k * j,
            t,
            k * j,
            False,
            16,
            num_warps=1,
            enable_fp_fusion=False,
        )
        return x

    @staticmethod
    def backward(ctx, g):
        y, prior, r, active, x, w = ctx.saved_tensors
        n, t, k, j, _ = y.shape
        dy = torch.empty_like(y)
        dw = torch.empty_like(w) if w is not None else None
        dr = r.new_empty(n * k * j)
        _filter[(triton.cdiv(n * k * j, 16),)](
            y,
            prior,
            r,
            active,
            x,
            g.contiguous(),
            dy,
            dr,
            w,
            dw,
            n * k * j,
            t,
            k * j,
            True,
            16,
            num_warps=1,
            enable_fp_fusion=False,
        )
        return dy, None, dr.sum(), None, dw
