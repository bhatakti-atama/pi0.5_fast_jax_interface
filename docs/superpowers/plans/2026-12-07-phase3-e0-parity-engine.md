# Phase 3 / E0 — Parity Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** complete (2026-12-07), on the CPU and a Colab TPU v5e-1. Both configs pass action parity on both devices; device p50 43.2 ms on the v5e (openpi 52.7 ms). Results: [docs/phase3-results.md](../../phase3-results.md). The default CPU run passes 53 tests and skips 2 TPU-only ones; those 2 passed on the v5e. Where execution differed from this plan: [As-built notes](#as-built-notes). Scope: roadmap step **E0** only. E1 onward each get their own plan.

**Goal:** A lean, inference-only π0.5 engine in plain JAX. It loads openpi's orbax checkpoints itself, never imports openpi, matches openpi's actions within the measured noise floor, and gets benchmarked on a Colab TPU with the same protocol as the Phase 1 baseline.

**Architecture:** A new `engine/` folder with its own `uv` env on JAX 0.12.1 (same pin as `lab/`). `engine/models/pi05/` holds config, checkpoint loading, SigLIP, Gemma blocks, the model, and host-side pre/post-processing. `engine/bench/` holds the parity check and the benchmark. E0 copies openpi's computation **on purpose**, including the parts E1 will remove: `lax.scan` over stacked layer weights (B8), the float-condition `while_loop` (B5), and three separate SigLIP calls. That way E1 gets a clean before and after. Correctness is checked at two levels. Stage activations (SigLIP output, prefix tokens, KV cache, first velocity) are saved from openpi on the CPU and used to find bugs. The gate is action-level parity against openpi's fixtures **on the same device**.

**Tech Stack:** Python 3.12, uv, JAX 0.12.1 (CPU locally, `jax[tpu]` on Colab), orbax-checkpoint, sentencepiece, Pillow, gcsfs, pytest.

**Spec:** [docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md](../specs/2026-12-04-pi05-tpu-inference-engine-design.md): §4.1 (the forward pass), §5 (separate engine, repo layout), §6 (benchmark protocol), §7 Phase 3 (§7.3 verification rules, roadmap row E0), §8/§8b (decisions). Project skills for every task: `benchmark`, `study-notes`, `colab-tpu` (Tasks 9–10). The openpi source in `third_party/openpi/src/openpi/` is the **definition of correct**: `models/pi0.py`, `models/gemma.py`, `models/siglip.py`, `models/tokenizer.py`, `transforms.py`, `policies/{libero,droid}_policy.py`.

**Working style (user decision, spec §8):** Claude writes all code; the user studies it. Every task ends with a **Study** note (the `study-notes` skill). Comments explain *why*, and name the openpi line being copied (`# openpi gemma.py: RMSNorm`).

## Global Constraints

- The engine **never imports openpi** (spec §5). It may import the project's own `reference/` modules that are pure numpy (`fixtures`, `metrics`, `parity_data`) or JAX-only (`benchlib`), through `pythonpath = . ../reference` in `engine/pytest.ini`, and through a `sys.path` insert in scripts (the same pattern as `lab/common/kbench.py`).
- Engine env: `engine/pyproject.toml`, `jax==0.12.1`, extra `tpu = ["jax[tpu]==0.12.1"]`, `requires-python = ">=3.12"`, `[tool.uv] package = false`. Never touch openpi's env or the lab env.
- **Where things run (user decision, 2026-12-07):** locally on the **CPU only**. `engine/conftest.py` sets `JAX_PLATFORMS=cpu` unless it's already set (copy `lab/conftest.py`). The RTX 3080 isn't used. Real-TPU parity and all timing run on Colab.
- Configs: `pi05_libero` (action_horizon 10, `discrete_state_input=False`, quantile norm) and `pi05_droid` (action_horizon 15, `discrete_state_input=True`, quantile norm). Both: action_dim 32, max_token_len 200, num_steps 10, 3 camera slots `base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb`, slot 3 blank (mask False). Robot action sizes: libero 7, droid 8.
- Model sizes: Gemma 2B (width 2048, depth 18, mlp 16384, 8 q heads, 1 kv head, head_dim 256, vocab 257152); action expert gemma_300m (width 1024, depth 18, mlp 4096, same heads); SigLIP So400m/14 (width 1152, depth 27, mlp 4304, 16 heads, patch 14, 224×224 → 256 tokens, head → 2048).
- Weights: the checkpoint stores float32. Load to the host, cast to **bfloat16** there, then `device_put` (spec §3: the cast happens on the CPU). openpi does the same (`policy_config.py:57`, `dtype=jnp.bfloat16`).
- **Dtypes must follow openpi exactly**, including its implicit promotions. Each one gets an explicit cast and a comment. Known cases: noise and `x_t` are float32, so `action_in_proj` (bf16 kernel) gives float32, and the time MLP runs in float32. `PaliGemma.llm` casts its inputs to bf16. RMSNorm computes in float32 and returns the input dtype. adaRMS's `Dense` runs in bf16. Attention logits are float32 (`preferred_element_type`), and the probabilities are cast back to bf16. RoPE computes in float32 and returns bf16. SigLIP's patch embedding and pos-embedding run in float32, then it casts to bf16. The Euler update `x_t + dt * v_t` is float32.
- Checkpoints and the tokenizer use openpi's cache layout. Checkpoints: `~/.cache/openpi/openpi-assets/checkpoints/<config>/{params,assets}`. Tokenizer: `~/.cache/openpi/big_vision/paligemma_tokenizer.model`. When a file is missing, download it anonymously with gcsfs from `gs://openpi-assets/...` / `gs://big_vision/...` (the same reason as `reference/openpi_runner.py`: no gsutil, no stale login).
- **Parity rule (spec §7.3, lossless):** compare engine `model_actions` (before output transforms) with openpi's fixture `model_actions` **from the same device type**: `results/fixtures/<config>/cpu` locally, `.../tpu` on Colab. Pass when `worst_max_abs ≤ floor.worst_max_abs` **and** `worst_rel_l2 ≤ floor.worst_rel_l2`. The floor comes from `results/phase1/noise-floor-<config>-cpu-vs-tpu.json` (made in Task 1). It replaces the GPU-vs-TPU floor, which the faulty 3080 makes suspect (spec §8b caveat). A failure is a bug to find with the stage activations. **Never loosen the tolerance without asking the user.**
- Stage-activation checks (Tasks 3–5) are debugging aids, CPU only, with `rel_l2 ≤ 1e-2` computed by `metrics.compare_actions`. Only the action-level gate decides pass or fail.
- Benchmarks follow spec §6 and the `benchmark` skill through `benchlib` (`time_calls`, `summarize_ms`, `stage_split`, `collect_metadata`, `write_result`, `result_path`). The result keys **match `reference/bench_openpi.py`** so E0 lines up with the Phase 1 baseline. Output: `results/phase3/<device-slug>-<config>-e0.json`.
- pytest markers: `checkpoint` (needs the local checkpoint and the Task 1 parity data; skipped with a reason when missing; minutes on CPU), `tpu` (needs a real TPU). Fast loop: `uv run --project engine pytest -m "not checkpoint"`.
- `results/fixtures/` is git-ignored (already the case). The activations from Task 1 are large and stay local.

## Review Focus

1. **A prompt longer than 200 tokens.** openpi truncates to 200 and sets the mask all True. Expect the same tokens and mask, not a crash or a silent change of length. Test in Task 6.
2. **A camera image that isn't 224×224** (a real robot camera is 480×640). openpi letterboxes with `resize_with_pad`. Expect pixel-identical model images. Test in Task 6, against a golden case from Task 1.
3. **Images as float in [0, 1] or channels-first**, which openpi's `_parse_image` accepts. Expect the same model input as the uint8 HWC version. Test in Task 6.
4. **`num_steps=1`** (used by the stage split). The float condition must run exactly one step. Expect a match with openpi's 1-step output. Test in Task 5, against `actions_1step`.
5. **The same inputs called twice in a row** (the benchmark does this 200 times). Expect identical outputs: no state carried between calls, no reuse of a donated buffer. Test in Task 7.

---

### Task 1: Parity data from openpi on the CPU (reference side)

**Files:**
- Create: `reference/parity_data.py` (pure numpy formats), `reference/make_parity_data.py` (runs openpi)
- Modify: `reference/make_fixtures.py` (add `--inputs-from DIR`: reuse an existing set's obs and noise instead of rebuilding frames from LeRobot, so the CPU set gets exactly the TPU set's inputs)
- Test: `reference/tests/test_parity_data.py`, `reference/tests/test_make_fixtures_inputs_from.py`
- Modify: `docs/phase1-baseline.md` (add a CPU-vs-TPU noise-floor row next to the GPU-vs-TPU one)

**Interfaces:**
- Produces (`reference/parity_data.py`, numpy only, also imported by the engine):
  - `ModelInputs` dataclass: `images: f32[3,224,224,3]` (slot order above, values in [−1, 1]), `image_masks: bool[3]`, `tokens: i32[200]`, `token_mask: bool[200]`, `state: f32[32]` (normalized, padded). No batch axis on disk.
  - `save_model_inputs(directory, inputs: dict[str, ModelInputs])` / `load_model_inputs(directory) -> dict[str, ModelInputs]`: one `<id>.npz` per fixture, plus `meta.json` with the ordered ids.
  - `save_activations(path, acts: dict[str, np.ndarray])` / `load_activations(path) -> dict[str, np.ndarray]`. Keys: `img_tokens` (3,256,2048), `prefix_tokens` (968,2048), `prefix_mask` (968,), `prefix_ar_mask` (968,), `kv_k` and `kv_v` (18,968,1,256) (batch axis dropped), `suffix_tokens_t1` (H,1024), `adarms_cond_t1` (1024,), `v_t1` (H,32), `actions_1step` (H,32). Everything is stored as float32 except the masks.
  - On disk, under `results/fixtures/<config>/`: `cpu/` (fixtures from `make_fixtures.py --device-label cpu`), `model_inputs/`, `activations/{f00,f01}.npz`, and `resize_case.npz` (keys `raw` uint8 (480,640,3), `model` f32 (224,224,3): openpi's model image for one LIBERO frame upscaled to 480×640).

- [ ] **Step 1: Write the failing tests.** In `test_make_fixtures_inputs_from.py`: `test_inputs_from_reuses_obs_and_noise` (with `openpi_runner.load_policy` and `model_space_actions` monkeypatched to fakes, running `main([... '--inputs-from', src])` on a 2-fixture source set writes fixtures whose obs, noise and ids equal the source's). In `reference/tests/test_parity_data.py`: `test_model_inputs_roundtrip` (two random ModelInputs save and load equal, dtypes kept, id order kept); `test_activations_roundtrip` (a dict of float32 and bool arrays round-trips); `test_load_model_inputs_rejects_wrong_shape` (a saved `tokens` of shape (199,) raises `ValueError` naming the key).
- [ ] **Step 2: Run them to make sure they fail:** `cd reference && uv run --project ../third_party/openpi pytest tests/test_parity_data.py tests/test_make_fixtures_inputs_from.py -v`. Expected: ImportError / unrecognized argument.
- [ ] **Step 3: Implement `reference/parity_data.py`** (validate shapes and dtypes on load) **and `--inputs-from`.**
- [ ] **Step 4: Run them to make sure they pass.** Same command. Expected: 4 passed.
- [ ] **Step 5: Implement `reference/make_parity_data.py --config <name>`.** Load the policy with `openpi_runner.load_policy`, then for every fixture in `results/fixtures/<config>/tpu`:
  - model inputs: `openpi_runner.prepare_observation(policy, f.obs)` → `ModelInputs` (stack the image dict in slot order, drop the batch axis);
  - activations for `f00` and `f01`: call openpi's own pieces on `model = policy._model` after `_model.preprocess_observation(None, obs, train=False)`. `model.PaliGemma.img(img, train=False)` per slot; `model.embed_prefix`; `model.PaliGemma.llm([prefix_tokens, None], mask=make_attn_mask(...), positions=...)` for the KV cache; `model.embed_suffix(obs, noise, ones(1))` for `suffix_tokens_t1` and `adarms_cond_t1`; one `llm([None, suffix], ..., kv_cache=..., adarms_cond=[None, cond])` plus `action_out_proj` for `v_t1` (build the masks and positions exactly as in `pi0.py::sample_actions.step`); `openpi_runner.model_space_actions(policy, f.obs, f.noise, num_steps=1)` for `actions_1step`;
  - `resize_case.npz` (libero only): upscale `f00`'s base image to 480×640 with PIL bilinear, run it through `prepare_observation`, and save the raw and model images.
  Read the inputs from the `tpu` set so the ids, frames and noise match the Colab fixtures exactly.
- [ ] **Step 6: Generate the CPU data** (slow: two openpi forwards per fixture on the CPU; run in the background, one config at a time, and check `free -g` first, since it needs ~10 GB of RAM):
  ```bash
  JAX_PLATFORMS=cpu uv run --project third_party/openpi python reference/make_fixtures.py --config pi05_libero --device-label cpu \
      --inputs-from results/fixtures/pi05_libero/tpu
  JAX_PLATFORMS=cpu uv run --project third_party/openpi python reference/make_parity_data.py --config pi05_libero
  # then the same two for pi05_droid
  ```
  Expected: `results/fixtures/<config>/{cpu,model_inputs,activations}` exist with 32/32/2 files.
- [ ] **Step 7: Measure the CPU-vs-TPU noise floor:**
  `uv run --project third_party/openpi python reference/noise_floor.py --a results/fixtures/<config>/cpu --b results/fixtures/<config>/tpu --label cpu-vs-tpu` for both configs.
  Expected: `results/phase1/noise-floor-<config>-cpu-vs-tpu.json`. Put the numbers in the reply next to the GPU-vs-TPU floor (libero 0.0079 / 0.0069). **If the libero floor is below 1e-3 or above 0.02, stop and ask the user before going on:** the tolerance for all of Phase 3 rests on it.
- [ ] **Step 8: Add the row to `docs/phase1-baseline.md` and commit** `reference/parity_data.py`, `reference/make_parity_data.py`, the test, the doc and the two noise-floor JSONs.

**Study:** why parity is checked on the *same* device (two correct programs round differently on different hardware), and what the CPU-vs-TPU floor measures. Primer §1.4 (fixed noise), §3.5.

---

### Task 2: Engine env, config, checkpoint loader

**Files:**
- Create: `engine/pyproject.toml`, `engine/pytest.ini`, `engine/conftest.py`, `engine/models/__init__.py`, `engine/models/pi05/__init__.py`, `engine/models/pi05/config.py`, `engine/models/pi05/assets.py`, `engine/models/pi05/weights.py`
- Test: `engine/tests/test_env.py`, `engine/tests/test_weights.py`
- Modify: `.gitignore` (`engine/.venv/`), `README.md` (engine setup lines)

**Interfaces:**
- Produces:
  - `config.GemmaConfig(width, depth, mlp_dim, num_heads, num_kv_heads, head_dim)`, `config.SiglipConfig(image_size, patch, width, depth, mlp_dim, num_heads, out_dim)`, `config.Pi05Config(name, action_horizon, discrete_state_input, robot_action_dim, norm_asset_id, action_dim=32, max_token_len=200, num_steps=10, vocab_size=257152, llm: GemmaConfig, expert: GemmaConfig, siglip: SiglipConfig)` (frozen dataclasses).
  - `config.get_config(name: Literal["pi05_libero", "pi05_droid", "tiny"]) -> Pi05Config`. `tiny` is for fast tests on random weights: llm (64, 2, 128, 8, 1, 16), expert (32, 2, 64, 8, 1, 16), siglip (image 28, patch 14, width 32, depth 2, mlp 64, heads 2, out 64), vocab 300, max_token_len 12, action_horizon 4. Norm asset ids: libero `physical-intelligence/libero`, droid `droid`.
  - `assets.checkpoint_dir(config_name) -> Path` and `assets.tokenizer_path() -> Path`. Each returns the local cache path and downloads it with anonymous gcsfs first when missing.
  - `weights.Params = dict` (a nested dict of arrays, the engine tree below).
  - `weights.load_params(ckpt_params_dir: Path, cfg: Pi05Config, dtype=jnp.bfloat16) -> Params`: orbax restore to numpy on the host, cast to `dtype` on the host, rename to the engine tree, then `jax.device_put`.
  - `weights.from_openpi_tree(flat: dict[str, np.ndarray]) -> Params` (renaming only; keys are openpi paths joined by `/` with the trailing `/value` removed).
  - `weights.random_params(cfg, key) -> Params` (same tree and shapes, small normal values, bf16) and `weights.expected_shapes(cfg) -> dict[str, tuple]` (flat engine path → shape).
- Engine tree (decided here; spec §9 left the mapping to the builder). Engine path ← openpi path. `L` = stacked layer axis; every name stays stacked exactly as stored (E0 keeps the stacks; E1 changes them).

  | engine | openpi (`PaliGemma/…` unless noted) |
  |---|---|
  | `siglip/patch/{kernel,bias}`, `siglip/pos_emb` | `img/embedding/{kernel,bias}`, `img/pos_embedding` |
  | `siglip/layers/ln1/{scale,bias}`, `ln2/…` | `img/Transformer/encoderblock/LayerNorm_0/…`, `LayerNorm_1/…` |
  | `siglip/layers/{q,k,v,o}/{kernel,bias}` | `…/MultiHeadDotProductAttention_0/{query,key,value,out}/…` |
  | `siglip/layers/mlp1/…`, `mlp2/…` | `…/MlpBlock_0/Dense_0/…`, `Dense_1/…` |
  | `siglip/final_ln/{scale,bias}`, `siglip/head/{kernel,bias}` | `img/Transformer/encoder_norm/…`, `img/head/…` |
  | `embed` | `llm/embedder/input_embedding` |
  | `llm/layers/{attn_norm,mlp_norm}` | `llm/layers/{pre_attention_norm,pre_ffw_norm}/scale` |
  | `llm/layers/{q,kv,o}` | `llm/layers/attn/{q_einsum,kv_einsum,attn_vec_einsum}/w` |
  | `llm/layers/{gating,linear}`, `llm/final_norm` | `llm/layers/mlp/{gating_einsum,linear}`, `llm/final_norm/scale` |
  | `expert/layers/{attn_norm,mlp_norm}/{kernel,bias}` | `llm/layers/{pre_attention_norm_1,pre_ffw_norm_1}/Dense_0/…` |
  | `expert/layers/{q,kv,o}` | `llm/layers/attn/{q_einsum_1,kv_einsum_1,attn_vec_einsum_1}/w` |
  | `expert/layers/{gating,linear}`, `expert/final_norm/{kernel,bias}` | `llm/layers/mlp_1/…`, `llm/final_norm_1/Dense_0/…` |
  | `action_in`, `action_out`, `time_mlp_in`, `time_mlp_out` (each `{kernel,bias}`) | top-level `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out` |

- [ ] **Step 1: Write the env and install.** Copy the `pyproject.toml` pattern from `lab/` and add the deps `orbax-checkpoint`, `sentencepiece`, `pillow`, `gcsfs`. Copy `pytest.ini` and `conftest.py` from `lab/` (CPU default; markers `checkpoint` and `tpu`; `checkpoint` tests skip with a reason when `assets.checkpoint_dir` would have to download, or when `results/fixtures/<config>/model_inputs` is missing).
  Run: `uv sync --project engine`. Expected: done; commit `engine/uv.lock`.
- [ ] **Step 2: Write `engine/tests/test_env.py`.** `test_jax_version` (`== "0.12.1"`), `test_cpu_default` (`jax.default_backend() == "cpu"`), and `test_orbax_reads_openpi_checkpoint` (marked `checkpoint`: the metadata of `pi05_libero/params` lists `PaliGemma/llm/layers/mlp/linear/value` with shape (18, 16384, 2048)). This pins that the new orbax can read openpi's OCDBT checkpoint. If it can't, find the oldest orbax that both runs on JAX 0.12.1 and reads it, pin that, and note it in the reply.
  Run: `cd engine && uv run pytest tests/test_env.py -v`. Expected: 3 passed.
- [ ] **Step 3: Write the failing tests** in `engine/tests/test_weights.py`:
  - `test_random_params_match_expected_shapes`: for `tiny`, the flattened `random_params` keys equal `expected_shapes` keys, every shape matches, every dtype is bf16.
  - `test_expected_shapes_real_config`: for `pi05_libero`, spot checks. `llm/layers/q` == (18, 8, 2048, 256), `expert/layers/kv` == (18, 2, 1, 1024, 256), `siglip/layers/q/kernel` == (27, 1152, 16, 72), `embed` == (257152, 2048), `expert/final_norm/kernel` == (1024, 3072).
  - `test_mapping_covers_checkpoint_exactly` (`checkpoint`): build the flat openpi key list from the checkpoint *metadata* (no array data). Every key maps exactly once, nothing is left over, and the mapped shapes equal `expected_shapes(get_config("pi05_libero"))`.
  - `test_load_params_dtype_and_values` (`checkpoint`): `load_params` gives bf16 everywhere, and `action_out/bias` equals the checkpoint's float32 values cast to bf16 (read that one array directly).
- [ ] **Step 4: Run them to make sure they fail.** Expected: ImportError.
- [ ] **Step 5: Implement `config.py`, `assets.py`, `weights.py`.**
- [ ] **Step 6: Run them to make sure they pass:** `uv run pytest tests/test_weights.py -v`. Expected: 4 passed.
- [ ] **Step 7: Commit.**

**Study:** what's in a checkpoint (names → arrays), why layers are stored stacked (`nn.scan`), and why that ties to B8. Primer §1 (model anatomy), spec §4.3 B8.

---

### Task 3: SigLIP image encoder

**Files:**
- Create: `engine/models/pi05/siglip.py`
- Test: `engine/tests/test_siglip.py`

**Interfaces:**
- Consumes: `Params["siglip"]`, `SiglipConfig`.
- Produces: `siglip.encode_image(p: dict, cfg: SiglipConfig, image: f32[B,H,W,3]) -> bf16[B, (H/patch)², out_dim]`. It copies `siglip.py::_Module` with `pool_type="none"`, `posemb="learn"`, the head applied: a float32 patch conv (`lax.conv_general_dilated`, VALID, stride = patch, NHWC/HWIO) plus bias plus pos_emb, then a cast to bf16, then `lax.scan` over the stacked 27 layers (pre-LN attention with q/k/v biases and query scaling by `head_dim**-0.5`, pre-LN MLP with `jax.nn.gelu` at its default `approximate=True`, which is what flax's `nn.gelu` is), the final LN, the head. LayerNorm: epsilon 1e-6, statistics in float32, the result in bf16 (copy flax's `LayerNorm(dtype=bf16)`). Attention: copy flax `MultiHeadDotProductAttention` / `dot_product_attention` in bf16.

- [ ] **Step 1: Write the failing tests:** `test_tiny_shapes` (tiny config, image (2, 28, 28, 3) gives bf16 (2, 4, 64)); `test_tiny_batch_independence` (encoding a batch of 2 equals encoding each image alone within bf16 rounding); `test_matches_openpi_img_tokens` (`checkpoint`): for `f00` and `f01`, each of the 3 slots of `encode_image(model_inputs.images[i][None])` matches `activations["img_tokens"][i]` with `compare_actions(...)["rel_l2"] ≤ 1e-2`. Print max_abs.
- [ ] **Step 2: Run them; the tiny tests fail** (ImportError).
- [ ] **Step 3: Implement `siglip.py`.**
- [ ] **Step 4: Run them; all pass:** `uv run pytest tests/test_siglip.py -v`. When the checkpoint test fails, compare layer by layer before changing tolerances (`superpowers:systematic-debugging`). The usual causes: gelu variant, LN epsilon or dtype, conv layout.
- [ ] **Step 5: Commit.**

**Study:** how a ViT turns a 224×224 image into 256 tokens (14×14 patches), and why the patch embedding runs in float32. Primer §1.2.

---

### Task 4: Gemma blocks and the prefix pass (KV cache)

**Files:**
- Create: `engine/models/pi05/gemma.py`, `engine/models/pi05/model.py` (prefix half)
- Test: `engine/tests/test_gemma.py`, `engine/tests/test_prefix.py`

**Interfaces:**
- Consumes: `Params["llm"]`, `Params["embed"]`, `Params["siglip"]`, `siglip.encode_image`, `parity_data.ModelInputs`.
- Produces (`gemma.py`, all copied from `gemma.py` in openpi):
  - `rms_norm(x, scale) -> same dtype as x`, and `ada_rms_norm(x, cond, kernel, bias) -> (y, gate)` (the modulation Dense runs in x's dtype; scale/shift/gate split into 3 along the last axis; `[:, None, :]`).
  - `apply_rope(x: [B,L,N,H], positions: i32[B,L]) -> same dtype` (max_wavelength 10000).
  - `make_attn_mask(input_mask: bool[B,N], ar_mask: bool[N]) -> bool[B,N,N]` (cumsum rule from `pi0.py`).
  - `prefix_forward(p_llm, cfg: GemmaConfig, x: bf16[B,T,D], mask: bool[B,T,T], positions: i32[B,T]) -> (k, v)`, each `bf16[L,B,T,1,H]`, with `lax.scan` over the stacked layers. Per layer: attn_norm, q (`BTD,NDH->BTNH`), kv (`BSD,2KDH->2BSKH`), RoPE on q and k, q scaled by `head_dim**-0.5`, grouped logits `BTKGH,BSKH->BKGTS` in float32, masked with `-2.3819763e38`, softmax, cast to bf16, `BKGTS,BSKH->BTKGH`, o (`BTNH,NHD->BTD`), residual, mlp_norm, gated MLP (`gelu(x@W0) * (x@W1) @ linear`, flax `nn.gelu` default), residual. Returns the per-layer k/v after RoPE (what openpi caches). The final norm output isn't needed for the prefix.
  - `ModelInputs` as a JAX pytree in `model.py`: `model.Inputs` NamedTuple with the same fields as `parity_data.ModelInputs` plus a leading batch axis of 1; `model.inputs_from_numpy(mi: parity_data.ModelInputs) -> Inputs`.
  - `model.embed_prefix(params, cfg, inp: Inputs) -> (tokens bf16[B,S,2048], input_mask bool[B,S], ar_mask bool[S])`. One `encode_image` call per slot, **3 separate calls like openpi** (E0 fidelity). Text: `embed[tokens] * sqrt(2048)` in bf16. Image masks are repeated over 256 tokens. ar_mask is all False.
  - `model.compute_prefix(params, cfg, inp) -> (kv_cache, prefix_mask)` (positions = `cumsum(mask) - 1`).

- [ ] **Step 1: Write the failing tests.** `test_gemma.py` (tiny/synthetic, fast): `test_make_attn_mask_prefix_lm` (input mask [1,1,1,0], ar [0,0,1,1] gives the exact expected 4×4 boolean matrix); `test_rope_position_zero_is_identity`; `test_rms_norm_dtype_and_value` (bf16 in, bf16 out; matches a float32 numpy formula within 2⁻⁸ relative); `test_prefix_forward_tiny_shapes` (k, v shapes `(2, 1, 5, 1, 16)` for tiny depth 2, T 5). `test_prefix.py` (`checkpoint`, f00 and f01): `prefix_tokens` vs `activations["prefix_tokens"]` (rel_l2 ≤ 1e-2), the masks equal exactly, `kv_k`/`kv_v` at layers 0 and 17 vs the activations (rel_l2 ≤ 1e-2 each).
- [ ] **Step 2: Run them; they fail** (ImportError).
- [ ] **Step 3: Implement** `gemma.py` (prefix parts) and the prefix half of `model.py`.
- [ ] **Step 4: Run them; they pass:** `uv run pytest tests/test_gemma.py tests/test_prefix.py -v`.
- [ ] **Step 5: Commit.**

**Study:** the prefix's job (build the KV cache once), MQA (8 query heads share 1 KV head, so the cache is ~18 MB), and what the prefix-LM mask allows. Primer §1.3, §1.5.

---

### Task 5: Suffix, denoising loop, `sample_actions`

**Files:**
- Modify: `engine/models/pi05/gemma.py` (suffix forward), `engine/models/pi05/model.py` (suffix + loop)
- Test: `engine/tests/test_suffix.py`

**Interfaces:**
- Consumes: Task 4's `compute_prefix`, `make_attn_mask`, `apply_rope`, `ada_rms_norm`.
- Produces:
  - `gemma.suffix_forward(p_expert, cfg, x: bf16[B,S,1024], adarms_cond: f32[B,1024], kv_cache, mask: bool[B,S,P+S], positions: i32[B,S]) -> bf16[B,S,1024]`. `lax.scan` over the layers with the cache's layer slice as scan input. adaRMS norms with gated residuals (`x + y * gate`), new k/v concatenated after the cached ones, then the final adaRMS norm.
  - `model.posemb_sincos(t: f32[B], dim, min_period=4e-3, max_period=4.0)` (einsum at `Precision.HIGHEST`, as openpi does).
  - `model.embed_suffix(params, cfg, x_t: f32[B,H,32], t: f32[B]) -> (tokens, input_mask, ar_mask, adarms_cond)`. ar_mask = `[True] + [False]*(H-1)`.
  - `model.sample_actions(params, cfg, inp: Inputs, noise: f32[1,H,32], *, num_steps: int) -> f32[1,H,32]`. `dt = -1/num_steps`, `lax.while_loop` with the condition `time >= -dt/2` starting from `(noise, 1.0)`, copying `pi0.py::sample_actions` (mask = repeated prefix mask concatenated with the suffix mask; positions = `sum(prefix_mask) + cumsum(suffix_mask) - 1`; velocity = `action_out` applied to the last H suffix outputs). **Keep the while_loop** (B5 is E1's job).
  - `model.make_sample_fn(cfg, num_steps) -> jitted (params, inp, noise) -> actions` (`num_steps` fixed at trace time).

- [ ] **Step 1: Write the failing tests:** `test_tiny_sample_actions_shape_and_finite` (tiny random params, num_steps 3: shape (1,4,32), float32, all finite); `test_tiny_num_steps_changes_output` (1 step ≠ 3 steps); `test_posemb_sincos_matches_formula` (numpy reference, dim 8); `checkpoint` tests on f00 and f01: `embed_suffix` at t=1 vs `suffix_tokens_t1` and `adarms_cond_t1`; one velocity vs `v_t1`; `sample_actions(num_steps=1)` vs `actions_1step`; `sample_actions(num_steps=10)` vs the `cpu` fixture's `model_actions`, judged with `compare_actions` against the Task 1 floor (`max_abs ≤ floor.worst_max_abs`, `rel_l2 ≤ floor.worst_rel_l2`).
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them; they pass:** `uv run pytest tests/test_suffix.py -v`.
- [ ] **Step 5: Commit.**

**Study:** flow matching as 10 Euler steps from noise (t=1) to actions (t=0), adaRMS (the time step changes every norm), and why each step re-reads all ~0.62 GB of expert weights (B3). Primer §1.4.

---

### Task 6: Host-side pre- and post-processing

**Files:**
- Create: `engine/models/pi05/preprocess.py`
- Test: `engine/tests/test_preprocess.py`

**Interfaces:**
- Consumes: `Pi05Config`, `assets.checkpoint_dir`, `assets.tokenizer_path`, `parity_data.ModelInputs`.
- Produces:
  - `preprocess.NormStats(q01: f32[d], q99: f32[d])` and `load_norm_stats(ckpt_dir, asset_id) -> dict[str, NormStats]` (`state`, `actions` from `assets/<asset_id>/norm_stats.json`).
  - `preprocess.Tokenizer(path, max_len)` with `.tokenize(prompt: str, state: np.ndarray | None) -> (tokens i32[max_len], mask bool[max_len])`, a copy of `tokenizer.py::PaligemmaTokenizer.tokenize` (cleanup, the pi05 discrete-state format with 256 bins, padding with 0/False, truncation with a mask all True).
  - `preprocess.resize_with_pad(img: uint8[H,W,3], h, w) -> uint8[h,w,3]`, a copy of `openpi_client/image_tools.py::resize_with_pad` (PIL bilinear, letterbox with zeros, the same rounding).
  - `preprocess.Preprocessor(cfg, norm_stats, tokenizer)` with `.inputs(raw_obs: dict) -> ModelInputs` (the libero or droid key mapping from the policy files; `_parse_image` handling of float and CHW; quantile normalization of the state; padding to 32; for droid, discretized state in the prompt) and `.outputs(model_actions: f32[H,32]) -> f64[H, robot_action_dim]` (quantile unnormalization with openpi's pass-through of the extra dims, then a slice to 7 or 8).

- [ ] **Step 1: Write the failing tests** (all `checkpoint`, since they need the tokenizer and the norm stats):
  - `test_inputs_match_openpi_all_fixtures[config]`: for all 32 fixtures of both configs, `Preprocessor.inputs(f.obs)` gives tokens and token_mask **exactly equal** to `model_inputs`, image_masks equal, images equal within 1e-6, state equal within 1e-6.
  - `test_outputs_match_openpi[config]`: `.outputs(f.model_actions)` vs `f.actions` within 1e-5 for all fixtures in the `cpu` set.
  - `test_long_prompt_truncates_like_openpi`: the prompt `"pick " * 300` gives tokens of length 200 and a mask all True.
  - `test_resize_with_pad_matches_openpi`: `resize_case.npz`'s `raw` through `.inputs` (as the base image) gives the base slot equal to `model` within 1e-6.
  - `test_float_and_chw_images_equal_uint8`: f00's base image as float `/255` and as CHW gives the same `ModelInputs.images` as uint8 HWC.
  - `test_droid_scalar_gripper`: `observation/gripper_position` as a 0-d array gives the same state as a shape-(1,) array.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement `preprocess.py`.**
- [ ] **Step 4: Run them; they pass:** `uv run pytest tests/test_preprocess.py -v`.
- [ ] **Step 5: Commit.**

**Study:** what happens before the model sees anything: tokens, the letterbox, quantile normalization. Why `pi05_libero` ignores the state while `pi05_droid` writes it into the prompt as text.

---

### Task 7: The engine API and the parity check

**Files:**
- Create: `engine/models/pi05/engine.py`, `engine/bench/__init__.py`, `engine/bench/parity.py`
- Test: `engine/tests/test_engine.py`, `engine/tests/test_parity_script.py`

**Interfaces:**
- Consumes: everything above; `reference/fixtures.load_fixtures`, `reference/metrics.compare_sets`, `benchlib.collect_metadata`, `benchlib.write_result`.
- Produces:
  - `engine.Pi05Engine(cfg: Pi05Config, params: Params, preprocessor: Preprocessor)`: the constructor, so tests can pass a tiny config, random params and a stub preprocessor.
  - `engine.Pi05Engine.load(config_name: str) -> Pi05Engine` (classmethod: `load_params(checkpoint_dir(name)/"params", cfg)`; the tokenizer and norm stats come from the checkpoint dir).
  - `Pi05Engine.model_actions(inp: ModelInputs, noise: f32[H,32], num_steps=10) -> np.f32[H,32]` (adds the batch axis, runs the jitted `make_sample_fn`, one compiled function per `num_steps`, cached).
  - `Pi05Engine.infer(raw_obs: dict, noise: f32[H,32]) -> np.ndarray` (the end-to-end view: preprocess → `device_put` → model → `device_get` → postprocess).
  - `Pi05Engine.device_call(inp: ModelInputs, noise, num_steps) -> Callable[[], jax.Array]` (inputs placed on the device once; the same contract as `openpi_runner.make_device_call`).
  - `bench/parity.py`, `main(argv) -> Path`: `--config`, `--fixtures DIR` (the same-device openpi set), `--floor FILE`, `--label`. Runs every fixture through `Pi05Engine.infer`'s model half (`model_actions(Preprocessor.inputs(f.obs), f.noise)`), so preprocessing is part of what's checked. `compare_sets` against the fixture `model_actions`. Writes `results/phase3/<device-slug>-<config>-parity-<label>.json` with `{tolerance: {...from floor}, passed: bool, ...compare_sets output}`. Exits with code 1 when not passed.

- [ ] **Step 1: Write the failing tests:** `test_engine.py` builds `Pi05Engine(get_config("tiny"), random_params(...), stub_preprocessor)` directly: `test_repeated_calls_identical` (`device_call` called 3 times gives bitwise-equal outputs; then `model_actions` twice gives equal outputs); `test_compiles_once_per_num_steps` (count traces with a Python side-effect counter inside the traced function: 2 calls each of num_steps 1 and 3 give 2 traces). `test_parity_script.py`: `test_parity_fails_above_floor` (monkeypatch `Pi05Engine` with a fake whose `model_actions` returns the fixture's values + 1.0, run on a two-fixture temp set: exit code 1, JSON `passed: false`); `test_parity_passes_on_exact` (the fake returns the exact values: `passed: true`).
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them; they pass.**
- [ ] **Step 5: The real local parity run** (CPU, slow, background, one config at a time):
  ```bash
  cd engine && uv run python -m bench.parity --config pi05_libero --fixtures ../results/fixtures/pi05_libero/cpu \
      --floor ../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json --label e0-cpu
  ```
  and the same for `pi05_droid`. Expected: `passed: true` for both. Report worst max_abs and rel_l2 next to the floor. When it fails: `superpowers:systematic-debugging`, starting from the stage activations; never loosen the tolerance.
- [ ] **Step 6: Commit** the code, tests and the two parity JSONs.

**Study:** what "lossless" means in numbers here: engine vs openpi on the same CPU, measured against the CPU-vs-TPU spread.

---

### Task 8: Benchmark harness and the local TPU compile check

**Files:**
- Create: `engine/bench/bench_engine.py`, `engine/tools/__init__.py`, `engine/tools/precheck_tpu.py`
- Test: `engine/tests/test_bench_engine.py`, `engine/tests/test_tpu_lowering.py`

**Interfaces:**
- Consumes: `Pi05Engine`, `benchlib.*`, `fixtures.load_fixtures`.
- Produces:
  - `bench_engine.run(engine: Pi05Engine, fixtures: list[Fixture], *, iters: int, label: str, results_root: Path) -> Path` does the work. `bench_engine.main(argv, results_root=Path("results")) -> Path` parses `--config`, `--fixtures DIR`, `--iters 200`, `--label e0`, loads `Pi05Engine.load(config)` and calls `run`. **The same result structure as `reference/bench_openpi.py`**: `device.{num_steps_10, num_steps_1, stage_split, first_call_ms, fixture}`, `end_to_end` (cycling through all fixtures with `Pi05Engine.infer`), `peak_memory_bytes`, minus `openpi_reported_infer_ms`, plus `ideal` = `{prefix_ms, suffix_total_ms, total_ms, measured_over_ideal}` from the spec §4.2 table (`"TPU v5 lite"`: 23 / 8 / 31; `"TPU v6 lite"`: 5 / 4 / 9; otherwise all `None`), and `load_ms` (checkpoint load time). Warm-up is the same as bench_openpi (1 first call timed separately + 5 discarded).
  - `precheck_tpu.main(argv)`: for each config, `jax.jit(sample_fn).trace(param_specs, input_specs, noise_spec).lower(lowering_platforms=("tpu",))` with `ShapeDtypeStruct`s from `expected_shapes` (no weights loaded), for num_steps 1 and 10. Prints OK per config.
- [ ] **Step 1: Write the failing tests:** `test_bench_writes_expected_keys` (`run` with a tiny `Pi05Engine`, a 2-fixture synthetic set and `iters=3`, into `tmp_path`: the JSON has every key above, `ideal.*` is `None` on CPU, and `stage_split` agrees with `benchlib.stage_split` applied to the two p50s); `test_lowers_for_tpu[pi05_libero|pi05_droid]` (calls `precheck_tpu.lower_config(name, num_steps=10)` and asserts the text contains `"while"`; CPU only, seconds, no checkpoint).
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them; they pass. Then run the whole suite:** `cd engine && uv run pytest -v` (checkpoint tests included). Expected: all pass, with `tpu` tests skipped.
- [ ] **Step 5: Commit.**

**Study:** the two views (device vs end-to-end) and the stage-split arithmetic. Why a TPU compile check on the CPU catches most problems before Colab. Primer §3.

---

### Task 9: Colab scripts and runbook

**Files:**
- Create: `engine/colab/setup_engine_tpu.sh`, `engine/colab/run_engine_tpu.sh`, `engine/tests/test_tpu.py`
- Modify: `docs/colab-tpu-runbook.md` (a new "Phase 3 / E0" section, in the same format as Phase 2's)

**Interfaces:**
- Consumes: `bench.parity`, `bench.bench_engine`, `tools.precheck_tpu`, the openpi TPU fixtures (in Google Drive from Phase 1 at `MyDrive/pi05_engine/results/fixtures/<config>/tpu`).
- Produces:
  - `setup_engine_tpu.sh`: idempotent. Copy `lab/colab/setup_lab_tpu.sh` and install `jax[tpu]==0.12.1` plus the engine deps into `engine/.venv` with `uv pip install --python`. Checks the device list.
  - `run_engine_tpu.sh [config ...]` (default: both): the **one command** that reproduces E0 on a TPU. For each config: fetch the checkpoint (via `assets`), copy that config's `tpu` fixtures from Drive into `results/fixtures/` when missing (and stop with a clear message if they're in neither place), run `pytest -m tpu`, `bench.parity --fixtures results/fixtures/<config>/tpu --floor ... --label e0-tpu`, `bench.bench_engine --label e0`, then copy `results/phase3/` to Drive after **each** config.
  - `engine/tests/test_tpu.py` (`tpu`): `test_backend_is_tpu`, and `test_tiny_engine_runs_on_tpu` (tiny random params, finite output).
- [ ] **Step 1: Write the scripts and `test_tpu.py`.** Check locally: `bash -n` on both scripts. `uv run pytest tests/test_tpu.py` gives 2 skipped on the CPU.
- [ ] **Step 2: Write the runbook section:** numbered cells (mount Drive → unpack the tarball from `reference/colab/pack.sh` → `setup_engine_tpu.sh` → `run_engine_tpu.sh`), an expected-output line per cell, a "Disconnected?" section, and the local command that copies `results/phase3/` home.
- [ ] **Step 3: Commit, then run `bash reference/colab/pack.sh`** so the tarball holds this commit.
- [ ] **Step 4: Hand off to the user.** They run the cells on a Colab TPU. Claude can't reach Colab (`colab-tpu` skill). Wait for the results.

**Study:** the Colab run is the first time the engine meets real TPU timing. What to watch in the output: parity `passed`, then device p50 next to the 52.7 ms baseline.

---

### Task 10: Results write-up and E0 sign-off

**Files:**
- Create: `docs/phase3-results.md`
- Modify: the spec (Phase 3 status line, E0 checked off), `README.md` (an E0 row), `docs/primer.md` (only if a measurement contradicts it), this plan (Status + As-built notes)

- [ ] **Step 1: Check the returned JSON metadata** (device kind, JAX 0.12.1, commit, `LIBTPU_INIT_ARGS`) before using any number (`colab-tpu` skill).
- [ ] **Step 2: Write `docs/phase3-results.md`:** one table per TPU generation. Rows: openpi baseline, E0. Columns: device p50/p99, prefix, per-step, end-to-end p50/p99, measured ÷ ideal, parity worst max_abs / rel_l2 vs the floor. Then a "what E0 tells E1" paragraph. E0 should land near the baseline (spec roadmap: "≈ baseline latency"). If it's more than run-to-run noise faster or slower, explain why before E1 (e.g. JAX 0.12.1 vs 0.5.3 compiler differences), and say whether E1's baseline is E0 (it should be).
- [ ] **Step 3: Update the spec, README, this plan's status and as-built notes. Run `cd engine && uv run pytest -m "not checkpoint"` one last time.** Commit.
- [ ] **Step 4:** `superpowers:finishing-a-development-branch`.

**Study:** E0 kept the stacked weights on purpose, so Phase 1's finding should still hold (`dynamic-slice` ~22% of device time). E1's plan opens by tracing E0 to confirm that before removing it.

---

## As-built notes

Where execution differed from the plan above, and why. Each change is in the code and covered by tests.

| # | Plan said | What was done | Why |
|---|---|---|---|
| 1 | Work in a worktree | Branch `phase3-e0-parity-engine` in the main checkout | `third_party/openpi`, `results/fixtures` and the checkpoint cache are local, git-ignored files, so a worktree wouldn't have them |
| 2 | `precheck_tpu` exposes `main()` | Also `lower_config(name, num_steps) -> str`, the unit `main()` loops over | The Task 8 test calls it |
| 3 | `load_params` reads the checkpoint | Added `weights.read_openpi_arrays` (orbax partial restore, optional dtype) and `weights.flatten` | A full float32 restore for the value test would need 12.4 GB of RAM |
| 4 | openpi CPU runs as written | `XLA_FLAGS=--xla_disable_hlo_passes=while-loop-invariant-code-motion`, under a `systemd-run` memory cap | JAX 0.5.3's CPU XLA hoists bf16→f32 copies of whole weight stacks (7.0 → 3.0 GiB on a probe). The first uncapped run was OOM-killed and crashed VS Code. The flag only moves identical converts, and it's recorded in the fixture metadata |
| 5 | Stage tolerances 1e-2 | KV cache 3e-2; the 1-step check compares the implied velocity (actions − noise); 1-step and 10-step tests split | JAX 0.5.3 vs 0.12.1 bf16 rounding drift, not a bug: openpi's tokens through our layer 0 match to 4e-5, and our SigLIP under 0.5.3 matches openpi at rel 1.6e-5. The action-level gate (the noise floor) is unchanged |
| 6 | Checkpoint names end in `/value` | `read_openpi_arrays` handles both layouts | `pi05_droid`'s checkpoint has no `/value` suffixes (openpi strips it only when every name has it) |
| 7 | — | Added `model.velocity(...)`, shared by the loop body and the 1-step test | One definition of a denoising step |
| 8 | `test_posemb_sincos` atol 1e-6 | atol 2e-4 | float64 reference vs float32 arguments near 1570 rad, where 1 ulp ≈ 1.2e-4. Code unchanged |
| 9 | `test_outputs_match_openpi` on the cpu fixtures | Uses the tpu fixture set | Post-processing is host numpy and doesn't depend on the device |
| 10 | `parity.main()` | `parity.run(argv, results_root) -> (code, path)`; `main()` calls `sys.exit` | Testable; same CLI behavior |
| 11 | E0 ≈ baseline latency | 9.5 ms faster than openpi on the v5e | Two things changed at once (implementation and XLA 0.5.3 → 0.12.1). Not attributed to E0's code; E1 opens by tracing E0. See [phase3-results.md](../../phase3-results.md#what-e0-tells-e1) |
| 12 | — | Final-review fixes: stale `.partial` downloads discarded, bytes prompts decoded, no roofline ideal for droid, a benchmark failure no longer aborts the next config, Colab deps pinned to `uv.lock` | Found by the whole-branch review |

Deferred minors: `test_long_prompt_truncates_like_openpi` checks the shape and mask but not the token values;
`siglip._attention` / `_encoder_layer` take an unused `num_heads` parameter.
