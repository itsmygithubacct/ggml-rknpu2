# Changelog

All notable changes to ggml-rknpu2. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

First changes of the fork (itsmygithubacct/ggml-rknpu2). Prompts are read about twice as fast on
RK3588.

### Fixed
- **NPU core pinning works.** The start-up check zeroed its output buffer without writing it to
  memory the NPU sees, so the CPU cache later overwrote the NPU's result and the check always
  failed. Jobs were never pinned to single cores. The buffer is now written out first.
- **All four fast cores on RK3588 boards that clock their two A76 pairs differently.** `llama-npu`
  kept only the cores with the highest rating, which on such boards (Orange Pi 5 Plus: 1024 and
  982) is two of the four: prompts read about a quarter slower. Cores within 80% of the fastest
  count as fast now. `tests/cpus.sh` checks the choice.
- The installer builds from source when the repository has no ready build to download, instead
  of stopping.

### Changed
- **NPU jobs sized to the prompt.** One job per weight piece and NPU core is prepared for batch
  sizes from 32 to 512 tokens (runtime dynamic shapes), and the smallest size that fits is used.
  Batches used to be padded to 128 tokens or more. On RK3588 batches of 32 tokens and up go to
  the NPU (`GGML_RKNPU2_MIN_M`).
- **Long weight rows are split** into equal pieces of at most 2048 values on RK3588 (4096 on
  RK3576), which the NPU runs two to three times faster per value. `GGML_RKNPU2_CHUNK_K`
  changes it.
- **One NPU allocation per weight**, with views for its pieces, and shared input and output
  buffers: far fewer file handles and allocations. Weights are converted to the NPU's layout by
  the backend's own Arm SIMD code on all CPU cores, checked against Rockchip's converter at start-up.
  The first prompt after loading is ready sooner.
- **Faster CPU operations** (`patches/llama.cpp-cpu.patch`): gated delta net, short convolution,
  RMS norm and sigmoid, used by hybrid models such as Qwen3.5 and LFM2. Same results to about
  one part in a million.
- `llama-npu` sets `GOMP_SPINCOUNT=20000000` unless it is set, so CPU threads waiting for the
  NPU keep the CPU clock up.
- Links point to the fork; guides are read from `docs/wiki`.

### Added
- `GGML_RKNPU2_PRECISION=int8`: quantized weights run in 8-bit on the NPU, with a scale per
  weight column and per token for each row piece. Faster and half the NPU memory, slightly less
  exact. Off by default.
- `GGML_RKNPU2_STATS=1` prints where the NPU's time went.
- Tests: the stand-in runtime models dynamic shapes, views of one allocation, int8, dirty cache
  lines that are written back over the NPU's result, and the rule that buffers must be attached
  again after a shape change. New cases for batch size changes, int8 against an exact int8
  reference, and a runtime without dynamic shapes.

## [0.2.1] - 2026-12-14

Makes it easy to see that the NPU is doing the work.

### Fixed
- **`llama-npu bench` compares the NPU with the CPU alone again.** Its second row used to switch
  only llama.cpp's weight repacking. Many chips and quant types are never repacked (Q6_K on
  RK3576, for example), so the NPU took the work in both rows and they showed the same speed.
  The benchmark now runs twice: once with the NPU, then with the NPU turned off.

### Added
- `the NPU is working` is printed once when the NPU takes its first prompt batch (in llama.cpp's
  log, shown with `-v`).
- `GGML_RKNPU2_DISABLE=1` turns the NPU off, to compare with the CPU or rule it out.

## [0.2.0] - 2026-12-13

Newer models, quicker answers on RK3588 and RK3576, and safer memory use on 4 GB boards.

### Added
- **Newer models work.** Built on a December 2026 llama.cpp (release b13235), so recent model
  families load now, for example LiquidAI LFM3 and models based on it. Qwen3, Gemma 3, LFM2,
  SmolLM3 and GLM-4 keep working.

### Changed
- **Answers are written faster on RK3588 and RK3576.** These chips have four fast and four slow
  CPU cores. llama.cpp used all eight, so the fast ones kept waiting for the slow ones.
  `llama-npu chat`, `serve` and `bench` now use only the four fast cores. Add `-t` or `-C` to
  choose the cores yourself.
- **No more running out of memory on 4 GB boards.** The NPU keeps its own 16-bit copy of the
  model. It used to be allowed 3 GB on any board; now it gets at most half the board's RAM
  (still 3 GB on 8 GB boards and up). What doesn't fit simply runs on the CPU.
- **The first question after loading a model is answered sooner.** Preparing the weights for
  the NPU now runs on all NPU cores at once instead of one.
- **Rockchip NPU runtime 2.5.0** (was 2.3.2). The installer downloads it from Rockchip, as
  before.
- The README now says plainly that answers match the CPU up to rounding: the NPU calculates in
  16-bit, so with bigger models a long answer can sometimes choose a different word where two
  were almost equally likely.

## [0.1.0] - 2026-10-24

First public release.

### Added
- **NPU backend for llama.cpp** on RK3588, RK3576, RK3566, RK3568 and RK3562. Prompt
  processing (batches of 128 tokens or more) runs on the NPU, answer generation stays on the
  CPU. Large matrix multiplications are split across all NPU cores (3 on RK3588, 2 on RK3576).
- **Works with any GGUF model.** Quantized weights (Q4_0, Q4_K, Q8_0 and the rest) are unpacked
  to 16-bit for the NPU once, when the model loads.
- **Never changes the answer.** Shapes the NPU can't take, weights that don't fit and runtime
  errors all fall back to the CPU.
- **One-line installer** for the board. Downloads a ready build (Ubuntu 22.04, Debian 12 or
  newer) or builds from source on older systems, and fetches Rockchip's NPU runtime from
  Rockchip. No root needed.
- **`llama-npu` command**: `chat`, `serve`, `bench`, `check`, `devices`, `update` and
  `uninstall`. Takes a `.gguf` file or a Hugging Face model name, and sets the llama.cpp
  options the NPU needs.
- **`llama-npu check`** finds the chip, NPU driver, permissions and runtime, and says how to fix
  what's missing.
- Settings through environment variables: NPU memory cap, cores, batch sizes, chip override.
- Built on llama.cpp `d89651a` and Rockchip runtime 2.3.2.

[Unreleased]: https://github.com/itsmygithubacct/ggml-rknpu2/compare/v0.2.1...main
[0.2.1]: https://github.com/itsmygithubacct/ggml-rknpu2/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/itsmygithubacct/ggml-rknpu2/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/itsmygithubacct/ggml-rknpu2/releases/tag/v0.1.0
