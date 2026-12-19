"""用 Triton 在 GPU 上以双精度递推信念。计算规则与 models.belief.Belief.sequence 一致。"""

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
    # 一行对应一个试次、一条感知链、一个节点。不同的行并行，同一行沿时间顺序递推。
    # 每行用 8 个槽位计算 6 档价值，多出的两列不读写有效数据。
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 8)
    mask = (row[:, None] < N) & (col[None, :] < 6)
    trial = row // K14
    # 内存顺序为试次、时间、链、节点、价值。K14 是每个时刻的链数乘以 14。
    off = 6 * (trial * T * K14 + row % K14)[:, None] + col[None, :]
    r = tl.load(R)
    prior = tl.load(Prior + col, col < 6, 0.0)[None, :]
    # 前向时 b 保存当前后验，反向时 b 保存从未来时刻传回的梯度。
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
            # 反向按时间倒序读取已保存的后验。在中心观测之前使用固定先验。
            prev = tl.load(X + ix - K14 * 6, mask & (t > 0), 0.0)
            prev = tl.where(t > 0, prev, prior)
        else:
            prev = b
        p = r * prev + (1.0 - r) * prior
        if W is not None:
            # 传入 W 表示期望更新，对六种可能观测精确求和。采样更新直接使用抽到的观测似然。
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
            # 对 raw / sum(raw) 求导。填充步的输出等于前一状态，梯度原样传回，参数不收梯度。
            d = g / z - tl.sum(g * (raw / z) / z, axis=1)[:, None]
            d = tl.where(valid, d, 0.0)
            dm = d * p
            dp = d * multiplier
            if W is not None:
                # W 同时影响噪声项、观测核和归一化分母。这里计算显式依赖 W 的部分，
                # 通过输入似然 Y 传递的另一部分梯度由外层自动微分沿 DY 计算。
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
            # 遗忘后的先验 p = r·prev + (1−r)·prior，对保持率 r 的导数为 prev−prior。
            dr += dp * (prev - prior)
            b = tl.where(valid, r * dp, g)
        else:
            b = tl.where(valid, raw / z, prev)
            tl.store(X + ix, b, mask)
    if BACK:
        tl.store(DR + row, tl.sum(dr, axis=1), row < N)


class BeliefRecursion(torch.autograd.Function):
    """连接自动微分与递推内核。先验和有效掩码是常量，各行共享一个记忆保持率。"""

    @staticmethod
    def forward(ctx, y, prior, r, active, w):
        """返回每一步的后验，并保存反向递推需要的中间状态。"""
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
        """分行累积保持率梯度，最后跨试次、感知链与节点求和。"""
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
