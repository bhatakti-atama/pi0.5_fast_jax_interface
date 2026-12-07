"""Real π0.5 matmul shapes, as (M, K, N) for (M×K) @ (K×N).

prefix_mlp: one Gemma-2B MLP up-projection over the ~968-token prefix
  (images + prompt). Many tokens → high arithmetic intensity → compute-bound.
suffix_mlp: one action-expert MLP up-projection over the action tokens
  (padded to 16 here; π0.5 sends 10 or 15). Few tokens → intensity ≈ M → memory-bound.
"""

LAB2_SHAPES = {
    "prefix_mlp": (968, 2048, 16384),
    "suffix_mlp": (16, 1024, 4096),
}
