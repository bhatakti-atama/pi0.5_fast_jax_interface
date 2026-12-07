"""Shape handling shared by both matmul kernels."""

from __future__ import annotations

from common.pad import pad_rows


def prepare(a, b, bm: int, bn: int, bk: int, *, pow2: bool = False):
    """Check shapes, pad M, and return (a_padded, m, bm_used).

    K and N come from weight matrices whose sizes we control (powers of two in
    π0.5), so they must divide the block. M is the number of tokens (968, 10,
    15...) and is padded instead. When M is small, bm shrinks so a 16-row suffix
    matmul isn't padded out to a 256-row block of zeros: to M rounded up to a
    multiple of 16 (the TPU bf16 tile height), or with pow2=True to the next power
    of two >= 16, because Triton only accepts power-of-two block sizes (M=40 →
    bm=64; 48 would fail to lower).
    """
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError(f"inner dimensions differ: a is {a.shape}, b is {b.shape}")
    if k % bk:
        raise ValueError(f"K={k} is not divisible by bk={bk}")
    if n % bn:
        raise ValueError(f"N={n} is not divisible by bn={bn}")
    small_bm = max(16, 1 << (m - 1).bit_length()) if pow2 else -(-m // 16) * 16
    bm = min(bm, small_bm)
    a_padded, m = pad_rows(a, bm)
    return a_padded, m, bm
