<p align="center"><img src="docs/images/banner.svg" alt="ggml-rknpu2: llama.cpp on the Rockchip NPU" width="760"></p>

<p align="center">
  <b>Run llama.cpp on your Rockchip board and let the NPU do the heavy lifting.</b><br>
  One install command, models straight from Hugging Face, the same answers as the CPU up to rounding.
</p>

<p align="center">
  <img alt="Platform" src="https://img.shields.io/badge/linux-arm64-informational">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

---

> **This is a fork** of [anand34577/ggml-rknpu2](https://github.com/anand34577/ggml-rknpu2)
> that reads prompts 2.3 to 2.6 times as fast on RK3588 (512 tokens), and short prompts 3.5 to 6
> times as fast. It sizes each NPU job to the prompt instead
> of padding it, splits long weights into pieces the NPU handles at full speed, fixes a check
> that kept the NPU cores from ever being used one per job, and speeds up the llama.cpp CPU
> steps that run between the NPU's. An optional 8-bit mode is faster again. Measurements and
> details: [What this fork changes](#what-this-fork-changes). The fork has no ready builds, so
> the installer builds it on the board (10 to 40 minutes).

## What it does

Rockchip chips like the RK3588 and RK3576 have an NPU, a small chip made for the large matrix
multiplications that language models spend most of their time on. llama.cpp normally ignores it
and does everything on the CPU.

ggml-rknpu2 is a llama.cpp backend that hands those multiplications to the NPU. In practice:

- **Reading your prompt** (the long text you paste in, a document, the chat history) is done in
  big batches, and those batches go to the NPU.
- **Writing the answer** happens one word at a time. That part stays on the CPU, which is better
  at it.
- **Answers stay the same.** Anything the NPU cannot take, or fails at, quietly runs on the CPU
  instead. The tests check that the NPU path and the CPU give the same text. The NPU rounds
  numbers a little differently from the CPU (16-bit), so on bigger models a long answer can now
  and then pick a different word where two were almost equally likely, as any change of
  hardware can.

It comes with `llama-npu`, a small command that sets llama.cpp up the right way for the NPU, so
you don't have to learn its flags first.

## Does my board work?

| Chip | NPU cores | Common boards |
|---|---|---|
| RK3588, RK3588S | 3 | Radxa ROCK 5, Orange Pi 5, Khadas Edge2, FriendlyElec NanoPC-T6 |
| RK3576 | 2 | Radxa ROCK 4D, Firefly ROC-RK3576-PC, Luckfox Omni3576 |
| RK3566, RK3568 | 1 | Radxa ROCK 3, Orange Pi 3B, Pine64 Quartz64 |
| RK3562 | 1 | Mostly industrial and tablet boards |

You also need:

- **64-bit Linux with Rockchip's vendor kernel.** That's the kernel most board makers ship
  (Radxa, Orange Pi, Armbian "vendor" images). It includes the `rknpu` driver. Mainline kernels
  don't work with Rockchip's runtime yet.
- **4 GB of RAM or more.** 8 GB is comfortable.

Not sure? Install it anyway and run `llama-npu check`. It tells you what's missing and how to
fix it. Without the NPU everything still works, just on the CPU.

## Install

On the board (over SSH is fine), run:

```sh
curl -fsSL https://raw.githubusercontent.com/itsmygithubacct/ggml-rknpu2/main/install.sh | bash
```

That's all. It takes a minute or two, needs no root, and puts everything in
`~/.local/share/ggml-rknpu2`. It downloads Rockchip's NPU runtime straight from Rockchip, and
on older systems (before Ubuntu 22.04 or Debian 12) it builds from source instead, which takes
10 to 40 minutes.

Open a new terminal afterwards so the `llama-npu` command is found.

## Use it

Chat in the terminal:

```sh
llama-npu chat Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q8_0
```

The first time, this downloads the model from Hugging Face (675 MB) and keeps it in
`~/.cache/llama.cpp`. Type your message and press Enter. `Ctrl+C` quits.

Chat in your browser, from any computer on your network:

```sh
llama-npu serve Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q8_0 --host 0.0.0.0
```

Then open `http://<board-ip>:8080`. The same address is an OpenAI-compatible API
(`/v1/chat/completions`), so tools like Open WebUI or Continue can use it.

Check that the NPU is really in use:

```sh
llama-npu devices     # should list: RKNPU2: Rockchip NPU (rk3588)
llama-npu check       # the full board check
```

All commands:

| Command | What it does |
|---|---|
| `llama-npu chat MODEL` | Chat in the terminal |
| `llama-npu serve MODEL` | Web chat and API on port 8080 |
| `llama-npu bench MODEL` | Speed test, with and without the NPU |
| `llama-npu check` | Check the board, driver and runtime |
| `llama-npu devices` | Show what llama.cpp can use |
| `llama-npu run PROGRAM` | Run any bundled llama.cpp program, like `llama-quantize` |
| `llama-npu update` | Install the latest release |
| `llama-npu uninstall` | Remove it |

`MODEL` is a `.gguf` file on the board or a Hugging Face name. Anything after the model goes
straight to llama.cpp, so every llama.cpp option still works.

On the RK3588 and RK3576, `chat`, `serve` and `bench` run llama.cpp on the four fast CPU cores
only (Cortex-A76 or A72). Mixing in the four slow cores makes writing the answer slower, not
faster. Pass `-t` or `-C` yourself to choose differently.

## Which model?

Any GGUF model that llama.cpp supports works, including recent architectures like Qwen3, Gemma 3,
LFM2 and LFM3, SmolLM3 and GLM-4. These are good first picks (all Apache 2.0):

| Model | Download | Board RAM |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q8_0` | 675 MB | 4 GB and up |
| `Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M` | 1.1 GB | 8 GB and up |
| `Qwen/Qwen3-1.7B-GGUF:Q8_0` | 1.8 GB | 8 GB and up |
| `Qwen/Qwen3-4B-GGUF:Q4_K_M` | 2.5 GB | 8 GB and up |

Why the RAM matters: the NPU works in 16-bit numbers, so it keeps its own unpacked copy of the
model's weights. That copy is about 3.5 times the size of a 4-bit model file. By default it may use
half the board's RAM, and never more than 3 GB. Whatever doesn't fit stays on the CPU. Mixture of
experts models (Qwen3-30B-A3B and the like) work too, but their expert layers always run on the
CPU. See
[Models and memory](https://github.com/itsmygithubacct/ggml-rknpu2/blob/main/docs/wiki/Models-and-memory.md).

## How fast is it?

It depends on the chip, the model and the prompt length, so measure it on your board:

```sh
llama-npu bench Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
```

You get two tables: one with the NPU, then one with the NPU turned off. `pp512` (reading a
512-token prompt) is the number the NPU changes. `tg64` (writing) runs on the CPU in both.
With `-v`, chat and serve also log `the NPU is working` once the NPU takes its first prompt. Please share your
results in [an issue](https://github.com/itsmygithubacct/ggml-rknpu2/issues). Real numbers
from real boards help everyone.

## Settings

The defaults suit most people. These environment variables change them:

| Variable | Default | Meaning |
|---|---|---|
| `GGML_RKNPU2_MEM_MB` | half the RAM, at most `3072` | Most memory the NPU copy of the weights may use, in MB. The NPU can address 4 GB at most. |
| `GGML_RKNPU2_CORES` | all (3 on RK3588, 2 on RK3576) | NPU cores to use |
| `GGML_RKNPU2_DISABLE` | unset | Set to `1` to turn the NPU off and run everything on the CPU |
| `GGML_RKNPU2_PRECISION` | `fp16` | `int8` computes quantized weights in 8-bit: faster and half the NPU memory, slightly less exact (see below) |
| `GGML_RKNPU2_MIN_M` | `32` on RK3588, else `128` | Smallest batch of tokens sent to the NPU |
| `GGML_RKNPU2_MAX_M` | `512` | Largest batch the NPU takes at once, bigger ones are split |
| `GGML_RKNPU2_CHUNK_K` | `2048` on RK3588, `4096` on RK3576 | Longest piece of a weight row in one NPU job, longer rows are split |
| `GGML_RKNPU2_STATS` | unset | Set to `1` to print where the NPU's time went when the program ends |
| `GGML_RKNPU2_SOC` | detected | Force the chip, e.g. `rk3576` |
| `GGML_RKNPU2_F32_WEIGHTS` | off | Also send 32-bit weights to the NPU (it computes them in 16-bit) |

Example: `GGML_RKNPU2_MEM_MB=3500 llama-npu chat model.gguf`.

## Documentation

The **[wiki](https://github.com/itsmygithubacct/ggml-rknpu2/tree/main/docs/wiki)** has step-by-step guides:
installing, your first chat, the browser chat and API, choosing a model, troubleshooting, and
building from source.

## Building from source

```sh
git clone https://github.com/itsmygithubacct/ggml-rknpu2.git
cd ggml-rknpu2
scripts/build.sh            # on the board, tuned for its CPU
dist/ggml-rknpu2/llama-npu check
```

`scripts/build.sh --help` lists the options. Tests run on any Linux PC, no board needed:
`tests/run.sh` checks the backend against a strict stand-in for the NPU on all five chips, and
`tests/e2e.sh` runs a small model through it and compares the answer with the CPU.

## How it works

The backend plugs into ggml, llama.cpp's compute library, like the CUDA or Vulkan backends do.
When llama.cpp plans a step, the backend accepts only the matrix multiplications the NPU handles
well: fixed model weights, batches of tokens big enough to be worth it (32 on RK3588, 128
elsewhere), and shapes the chip supports. On first use it converts each weight to 16-bit (or
8-bit) in the NPU's own memory layout and keeps it there. The output is split by columns across
the NPU cores, which run at the same time. Everything else goes to llama.cpp's normal CPU code.

The code is in [`backend/`](backend). [`patches/llama.cpp.patch`](patches/llama.cpp.patch) is
the 11-line change that registers it with llama.cpp,
[`patches/llama.cpp-cpu.patch`](patches/llama.cpp-cpu.patch) speeds up four CPU operations, and
[`versions.env`](versions.env) pins the llama.cpp commit and Rockchip runtime it's tested with.

## What this fork changes

Measured on an RK3588 board (Orange Pi 5, 16 GB, NPU driver 0.9.8, Rockchip runtime 2.5.0, the
CPU and NPU clocks left on their default on-demand settings, llama.cpp on the four fast cores).

Speed from `llama-bench -p 32,128,512 -n 64 -t 4 -r 3` (tokens per second, mean ± spread of
three runs). `ppN` reads an N-token prompt, `tg64` writes 64 tokens. NPU rows use
`--repack 0`, as `llama-npu` does, which costs some writing speed compared with the CPU-only
rows (see [Speed and settings](docs/wiki/Speed-and-settings.md)).

**Qwen2.5 1.5B Instruct, Q4_K_M**

| Tokens per second | pp32 | pp128 | pp512 | tg64 |
|---|---|---|---|---|
| CPU only (original build) | 49.8 ± 0.0 | 55.3 ± 0.2 | 54.9 ± 0.2 | 19.3 ± 0.6 |
| original ggml-rknpu2, NPU | 22.4 ± 0.0 | 34.6 ± 0.2 | 91.5 ± 1.8 | 16.5 ± 0.0 |
| CPU only (fork build) | 55.7 ± 1.0 | 55.4 ± 0.2 | 54.8 ± 0.1 | 19.2 ± 0.0 |
| **fork, NPU fp16** | 107.5 ± 17.8 | 216.0 ± 32.1 | 235.4 ± 2.5 | 16.0 ± 0.6 |
| fork, NPU int8 | 191.4 ± 5.1 | 247.1 ± 51.5 | 258.9 ± 1.3 | 16.4 ± 0.1 |

**[vllm-sr/d3-nano](https://huggingface.co/vllm-sr/d3-nano), Q8_0**, a Qwen3.5 2B fine-tune that picks one of several
options in a single pass (a hybrid model with gated delta net layers)

| Tokens per second | pp32 | pp128 | pp512 | tg64 |
|---|---|---|---|---|
| CPU only (original build) | 70.5 ± 0.0 | 72.9 ± 0.2 | 67.3 ± 1.3 | 9.9 ± 0.0 |
| original ggml-rknpu2, NPU | 31.7 ± 0.4 | 39.2 ± 0.3 | 88.2 ± 4.2 | 9.6 ± 0.0 |
| CPU only (fork build) | 72.3 ± 0.1 | 75.8 ± 0.8 | 67.4 ± 1.1 | 10.0 ± 0.1 |
| **fork, NPU fp16** | 117.7 ± 12.0 | 199.9 ± 0.4 | 201.6 ± 2.6 | 9.8 ± 0.1 |
| fork, NPU int8 | 140.8 ± 27.9 | 228.4 ± 40.5 | 248.0 ± 9.8 | 9.9 ± 0.0 |

The original sends prompts shorter than 128 tokens to the CPU, and without repacking the CPU
reads them slowly, hence its low pp32 and pp128.

**Accuracy**, d3-nano on 240 public multiple-choice questions, 180 with two to five options and
60 with 77 options (each answer is the option with the highest score after one prompt):

| | Same choice as CPU | Right answers | Mean time per question (2 to 5 options / 77 options) |
|---|---|---|---|
| CPU only | - | 211 of 240 | 2.31 s / 9.78 s |
| original ggml-rknpu2, fp16 | 237 of 240 | 210 of 240 | 1.89 s / 7.04 s |
| **fork, fp16** | 237 of 240 | 210 of 240 | **0.87 s / 3.60 s** |
| fork, int8 | 235 of 240 | 210 of 240 | 0.66 s / 2.69 s |

The fork's fp16 run chose the same option as the original in all 240 questions, with option
probabilities within 0.005 of the original's. int8 differed from the original in 2 of 240.

**Why it is faster**

- **Jobs sized to the prompt.** The NPU runtime can switch one prepared job between several
  batch sizes. The fork prepares sizes from 32 to 512 tokens and picks the smallest that fits,
  where the original padded every batch to 128 or more and built a separate job per size.
- **Long weight rows are split.** On RK3588 a row longer than 2048 values runs two to three
  times slower per value on the NPU, so the fork splits it into equal pieces and adds the
  results. (`GGML_RKNPU2_CHUNK_K` changes the piece size.)
- **All three cores, one job each.** The original checked at start-up whether jobs can be pinned
  to single NPU cores, but it zeroed the result buffer without writing that to memory the NPU
  sees, so the cache later overwrote the NPU's answer and the check always failed. Pinning was
  therefore never used. The fork writes the buffer out first.
- **One NPU allocation per weight.** All of a weight's pieces are views of one allocation, the
  weight conversion is done by the backend itself with Arm SIMD code (checked against Rockchip's
  converter at start-up), and runs on all fast cores. The first prompt after loading is ready
  sooner.
- **Faster CPU steps between the NPU jobs.** Once the NPU is fast, the CPU's share dominates.
  The second patch speeds up the gated delta net, short convolution, RMS norm and sigmoid
  operations llama.cpp uses for newer hybrid models (Qwen3.5, LFM2); they match the old code to
  about one part in a million.
- **The CPU threads wait a little longer.** `llama-npu` sets `GOMP_SPINCOUNT=20000000` (about
  50 ms of spinning before a waiting CPU thread sleeps). Otherwise the threads sleep while the
  NPU works, and the on-demand governor lowers the CPU clock for the next CPU step. An idle
  server still sleeps. Set `GOMP_SPINCOUNT` yourself to override.

**8-bit (`GGML_RKNPU2_PRECISION=int8`).** Each weight column and each token's activations are
scaled to 8-bit per row piece, the NPU multiplies them exactly in integers, and the result is
scaled back. Only quantized weights (Q4, Q8 and so on) use it; 16-bit weights stay 16-bit. It
needs half the NPU memory and is faster, but the activations lose precision, more so when one
value is much larger than the rest of its row. On the d3 test below it chose the same answer as
the CPU in 235 of 240 questions (16-bit: 237). Try it on your own task before relying on it.

**Things that did not help** (so nobody has to try them again): two jobs per NPU core at once,
sending small batches to the CPU instead, uncached weight memory (it gives wrong results), and
all eight CPU cores (slower than the four fast ones).

## Contributing

Bug reports, board test results and pull requests are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md). For security issues, see [SECURITY.md](SECURITY.md).

## License

MIT, see [LICENSE](LICENSE). ggml-rknpu2 builds on [llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT) and uses Rockchip's NPU runtime, which it downloads from Rockchip and does not
redistribute. Details in [THIRD_PARTY.md](THIRD_PARTY.md).

This is an independent project. It is not affiliated with or endorsed by Rockchip, Meta or the
llama.cpp maintainers.
