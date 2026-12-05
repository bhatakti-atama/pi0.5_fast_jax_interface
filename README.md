# π0.5 TPU inference engine

An open-source, low-latency inference engine for Physical Intelligence's π0.5
vision-language-action model (the JAX version in
[openpi](https://github.com/Physical-Intelligence/openpi)), targeting Google
Cloud TPUs at batch size 1: one robot sends one observation and gets one
action chunk back as fast and as consistently as possible.

Start with the [primer](docs/primer.md) (the model, the hardware, the tools),
then the [design](docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md).
Phase 1 (measuring stock openpi) follows
[this plan](docs/superpowers/plans/2026-12-04-phase1-baseline.md).

## Setup (Phase 1: stock openpi)

```bash
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi third_party/openpi
git -C third_party/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C third_party/openpi submodule update --init --recursive
cd third_party/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e . && cd -

# check it works
uv run --project third_party/openpi pytest reference/tests/test_env.py -v
```

## Troubleshooting

(none yet)
