# Strata for RDNA4: Muse-Glimmer 1.5 30B, faster on the RX 9070 XT

This branch is [Strata](https://github.com/Niko1221/Strata) with a faster AMD engine for **Muse-Glimmer 1.5 30B**. From about 4,000 tokens of context on it writes 2 to 5 times as fast, it reads long texts 1.5 to 2 times as fast, and it hardly ever reads a long conversation again when something else comes in between.

It is an independent experiment, not an official Strata release. It was made for and tested on **one PC with a Radeon RX 9070 XT (16 GB)**. Strata's own README follows [at the end](#stratas-own-readme).

At 92,000 tokens of context:

| What you wait for | Before | This branch | Gain |
|---|--:|--:|--:|
| First token after a short message (61 new tokens) | 434 ms | 114 ms | 3.8x |
| First token after a typical tool result (232 new tokens) | 1,098 ms | 311 ms | 3.5x |
| Writing at temperature 1 | 29 tok/s | 125 tok/s | 4.3x |
| Reading new text | 637 tok/s | 1,187 tok/s | 1.9x |

"Before" is Strata 0.2.38 with the picture prefix cache of [pull request 11011](https://github.com/Niko1221/Strata/pull/11011), on the same PC with the same settings.

[Results](#results) · [What is different](#what-is-different) · [Build and run](#build-and-run) · [Switches](#switches) · [What it costs](#what-it-costs) · [Tests](#how-it-was-tested) · [Known limits](#known-limits) · [Upstream](#how-it-relates-to-upstream)

## Results

Before → after, medians of 8 runs in two A-B-B-A sequences, with synthetic prompts and the drafter on:

| Context | First token, 61 new tokens, ms | First token, 232 new tokens, ms | Reading, tok/s | Writing at temperature 1, tok/s | One round, ms |
|--:|--:|--:|--:|--:|--:|
| 1,024 | 102 → 78 | 764 → 242 | | 82.4 → 131.1 | 48.9 → 34.4 |
| 4,096 | 121 → 79 | 773 → 245 | | 61.5 → 145.3 | 56.0 → 34.8 |
| 8,192 | 134 → 80 | 786 → 249 | | 66.4 → 145.9 | 59.2 → 34.9 |
| 16,384 | 168 → 84 | 828 → 255 | 959 → 1,464 | 56.2 → 133.1 | 66.6 → 35.2 |
| 32,768 | 223 → 89 | 883 → 267 | 884 → 1,397 | 41.9 → 126.9 | 81.4 → 35.8 |
| 49,152 | 283 → 95 | 939 → 278 | 794 → 1,325 | 39.2 → 124.0 | 95.5 → 36.3 |
| 65,536 | 342 → 102 | 1,006 → 290 | 718 → 1,260 | 34.8 → 119.0 | 112.4 → 36.9 |
| 92,160 | 434 → 114 | 1,098 → 311 | 637 → 1,187 | 28.8 → 124.8 | 134.4 → 37.9 |
| 114,688 | 520 → 126 | 1,190 → 329 | 566 → 1,112 | 26.6 → 116.0 | 155.1 → 38.7 |
| 126,000 | 559 → 126 | 1,232 → 338 | 525 → 1,059 | 23.9 → 118.4 | 166.0 → 39.1 |

- **First token** is the wait after a message when the conversation is still in the cache.
- **One round** is one step of the drafter plus one check by the model. It hardly depends on the context any more.
- **Writing speed** also depends on how well the text can be guessed. A third sequence with other texts gave 23 → 100 tok/s at 92,160 tokens: other numbers, the same factor.
- An agent session of 40 steps, from 45,000 to 66,000 tokens, took 95 instead of 262 seconds.
- Pictures are encoded 5 to 9 times as fast on the CPU. A question about a new 336x336 picture took 5.2 instead of 32.9 seconds until the first token.

### Reading that is no longer done twice

This is saved work, not a faster model, so it is listed on its own. At about 78,000 tokens:

| What comes in between | Before | This branch |
|---|--:|--:|
| A title request or a sub-agent, then the next step | about 89 s | about 1 s |
| The same request again, or a stopped reply | about 89 s | 0.1 s |
| Two agent sessions in turns | 29 to 90 s per step | about 1 s per step |

The seconds are calculated from replayed agent requests and the measured reading speed. On the card, the step after a title request took 0.49 s with 432 new tokens.

## What is different

| Area | Change | Effect |
|---|---|---|
| Server | With one slot, requests run one after the other in order of arrival. Tags in long prompts are found faster. `"seed": -1` gives every request a fresh seed | A second request no longer stops the first one and wipes its cache |
| Conversations | Copies of the sliding window and of whole conversations in host RAM, at most 2 GiB. When it is full, the copy that saves the least reading goes first | Going back to another conversation takes about 0.1 s plus reading what is new |
| Reading | Faster prompt kernels: matrix products, attention for short pieces, no waiting between steps | See the table |
| Writing | A new attention for RDNA4 with FP16 matrix instructions, fused projections, CU mode for some kernels | The time per round is nearly independent of the context |
| Drafts | The drafter proposes a small tree of continuations instead of one chain, and draws them at random like the model does | About 20 % more tokens per round from the trees. Which words the model prefers does not change |
| Pictures | A new encoder for AVX-512 and AVX2 | 5 to 9 times as fast |

The code is in `engine/src/glimmer/`: `hip/glimmer_hip_decode_attn.cuh` (attention), `hip/glimmer_hip_fused.cuh` (projections), `glimmer_draft_tree.hpp` (draft trees), `glimmer_kv_keep.hpp` (copies of conversations) and `glimmer_vision_cpu.hpp` (pictures). The order of requests is in `terminal/serve/turn_lock.py`.

## Build and run

You need Linux, a Radeon RX 9070 or 9070 XT with 16 GB, 32 GB of RAM, ROCm with HIP (tested: ROCm 10.2.0, HIP 7.17), CMake, Ninja, a C++20 compiler and Python 3.10 or newer.

**1. Build the engine** (less than a minute):

```bash
git clone --branch strata-main-rdna https://github.com/nmmiklos/Strata.git
cd Strata
cmake -S engine/src/glimmer -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON \
      -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip -j 6
(cd build-hip && ctest --output-on-failure)          # five tests, no graphics card needed
```

**2. Get the model.** All three files are in [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF). If Strata already runs Muse-Glimmer on your PC, you have them.

| File | Size |
|---|--:|
| `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | 11.76 GiB |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (drafter) | 1.53 GiB |
| `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (pictures) | 1.91 GiB |

The server also needs the tokenizer as a folder. The engine writes it from the model file:

```bash
./build-hip/strata-glimmer --export-tokenizer /path/to/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf /path/to/models/tokenizer
```

**3. Write a run profile**, for example `my-glimmer.json`. These are the tested settings:

```json
{
  "exe": "/path/to/Strata/build-hip/strata-glimmer",
  "args": [
    "--model", "/path/to/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
    "--max-context", "131072",
    "--parallel", "1",
    "--kv", "auto",
    "--draft", "/path/to/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
    "--mmproj", "/path/to/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "--vision-mode", "cpu"
  ],
  "cwd": "/path/to/models",
  "tokenizer": "/path/to/models/tokenizer",
  "model_name": "muse-glimmer-1.5-30b",
  "aliases": ["glimmer"],
  "arch": "muse-glimmer",
  "backend": "hip",
  "family": "glimmer",
  "log": "/path/to/models/strata-glimmer.log",
  "lib_dirs": [],
  "host": "127.0.0.1",
  "port": 8082,
  "drafting": "off",
  "glimmer_draft": "/path/to/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
  "glimmer_mmproj": "/path/to/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
  "glimmer_vision_device": "cpu",
  "sampling": { "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": -1 },
  "lazy_load": true
}
```

- `"drafting": "off"` concerns other models. The drafter of this one is on through `--draft`.
- `"lazy_load": true` loads the model with the first message, so the server can run all day without taking graphics memory. Write `--max-context` and not `--ctx` then: with `--ctx` the server reports a context of 4,096 until the model is loaded. The chat page also says until then that pictures are off. A POST to `/load`, like the one to `/unload` below, loads the model right away. Over the API a picture works as the first message, too.
- `"seed": -1` needs the server files of this branch. The original ones do not start with it.

**4. Start the server** from this checkout. The engine alone is not enough, part of the gain is in the server files:

```bash
python3 -m venv .venv && .venv/bin/pip install -r terminal/requirements.txt
export STRATA_PYTHON=$PWD/.venv/bin/python
./terminal/bin/strata serve --profile my-glimmer.json --plan      # checks the profile, starts nothing
./terminal/bin/strata serve --profile my-glimmer.json
```

The chat page is at `http://127.0.0.1:8082/`, the OpenAI-compatible API at `http://127.0.0.1:8082/v1`. To give the graphics memory back, for example before a game:

```bash
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8082/unload
```

**As a service**, started at login: save this as `~/.config/systemd/user/strata-glimmer.service`, change the paths, and run `systemctl --user enable --now strata-glimmer`.

```ini
[Unit]
Description=Strata, Muse-Glimmer 1.5 30B (RDNA4 branch)

[Service]
Environment=STRATA_PYTHON=%h/Strata/.venv/bin/python
ExecStart=%h/Strata/terminal/bin/strata serve --profile %h/Strata/my-glimmer.json
Restart=on-failure
RestartSec=5
TimeoutStopSec=90

[Install]
WantedBy=default.target
```

**Tips for long conversations**

- Let your client send the reasoning back (`reasoning_content`). In OpenCode that is `"compatibility": {"reasoningField": "reasoning_content"}` at the model. Without it fewer conversations fit into the 2 GiB, and an older mistake in the server can cause long reads (see [Known limits](#known-limits)).
- Keep the model loaded during a session. Unloading forgets all conversations, and reading 77,000 tokens again takes about a minute.
- Do not change the system text, the tools or the effort level in the middle of a long conversation. Everything after the change is read again.

## Switches

In normal use set none of them. They are environment variables of the engine, except the first one.

| Switch | Effect |
|---|---|
| `--kv-host-mib N` in `args`, or `GLIMMER_KV_HOST_MIB=N` | RAM for the copies of conversations, 2048 if not set. `0` turns them off |
| `GLIMMER_KEEP_KV=0` | Also the old rules for keeping the prompt cache |
| `GLIMMER_DECODE_ATTN=fp32` | Old attention for replies |
| `GLIMMER_SPLIT_ATTN_ROWS=16` | Old attention for follow-ups of 17 to 512 tokens |
| `GLIMMER_FUSED_PROJ=0` | Separate launches for the projections |
| `GLIMMER_DRAFT_TREE=0` | One chain of 15 guesses instead of a tree |
| `GLIMMER_DRAFT_TEMP=0` | With the line above: the drafter proposes its most likely token again |

- **The three attention and projection switches together** give the same rounding as before, and turn the trees off too. Reading keeps its whole gain, but writing is then only 1.3 to 1.5 times as fast as before.
- **The last five together** give the old replies back, token for token.

## What it costs

- **Up to 2 GiB more host RAM** for the copies of conversations. The engine makes no copy when less than 4 GiB would stay free. No additional VRAM.
- **More power while writing** (about 264 W before, 301 W now), because the card computes instead of waiting. Energy per written token goes down from 8.9 to 2.8 J.
- **Heat and noise while it reads long texts:** up to 96 °C at the hottest spot of the card in the tests. Its limit is 110 °C.
- **Replies are worded differently** than with the original engine, because the new kernels round differently and drafts are drawn at random. How good they are is in the next section.

## How it was tested

| Question | Result |
|---|---|
| Does anything break? | Server tests: 3,541 passed, 44 skipped, 0 failed. Five engine tests passed. The tests of the cache rules noticed all 96 mistakes planted in them |
| Does the model ever read wrong rows from its cache? | Every cached row on the card was compared with what was computed for its text: 29.9 million comparisons in 900 requests, 0 wrong. Mistakes planted to test the test: 22 of 22 noticed |
| Are the old replies still possible? | With the five switches above, 47 of 47 replies are the same token for token, with and without the drafter |
| Is it as accurate? | Change of the loss on real text: -0.002 ± 0.006 nats per token (18 texts of 16,000 tokens) and -0.001 ± 0.005 (8 texts of 60,000 to 120,000). One stricter limit for the difference between the two engines, set before the test, was missed by a little |
| Does it write code as well? | 16 small tasks with hidden tests. At temperature 1, three rounds: 44 of 48 solved before, 43 now. At temperature 0: 16 and 14 of 16, which can be chance (p = 0.48) |
| Does it find facts in long texts? | 260 questions at 14,000 to 113,000 tokens: 243 right with both engines |
| Does it hold up in daily use? | A short working day with four conversations in turns, 168 messages in 12 minutes: nothing mixed up, no crash. The longest wait was 18 s, without the first message of each conversation |

The main table was measured with commit `37e5b1b`. The commits after it change only the copies in host RAM, not the code for the card.

The work was done with Claude Code. Every group of changes was reviewed and tested by a second model (GPT 6.3 Astra or Claude Fable 5.2), and what they found was fixed.

## Known limits

- **Only one card was tested**, an RX 9070 XT (gfx1201). The new attention is used on gfx1200 and gfx1201 only. Other AMD cards keep the old one. For them the code was compiled, but not run.
- **Not built or tested:** NVIDIA, Intel, Metal and Windows. The project's own quality test against the full-precision model (Golden-36) was not run either, because its reference data is not public and the model does not fit this PC.
- **The server files serve all models.** They were tested with stand-in engines, not with a real Qwen engine.
- **It was tested for hours, not weeks.** The rule for which copy goes first is the newest part. If it ever makes trouble, use `--kv-host-mib 0`.
- **More conversations in turns than fit into 2 GiB** are read again when they come back, for example five of 78,000 tokens each.
- **The copies need one slot.** With `--parallel 2` they are off.
- **A client that hangs up during a picture request** still drops the live conversation from the cache.
- **Clients that leave out the reasoning** can cause long reads. The server puts missing reasoning back by the text of the answer and the end of the message before it. When both come twice in one conversation, both places get the newest reasoning, and everything after the older place is read again. Upstream's current version does this too.

## How it relates to upstream

- **Base:** upstream shortly after 0.2.38, plus the four commits of [pull request 11011](https://github.com/Niko1221/Strata/pull/11011) (`a274f53`). On top of that are 55 commits up to `e4d1856`, the tested state. Only this README came after it.
- **Not merged with newer upstream versions.** On 23 December 2026 upstream was 129 commits ahead (`112694e`, after 0.2.40). A trial merge stopped in eight files, and the result would have to be tested again.
- **Overlap:** upstream has since added its own fix for requests that cut each other off ([pull request 10917](https://github.com/Niko1221/Strata/pull/10917)) and its own faster picture encoder.
- **Related:** [issue 10996](https://github.com/Niko1221/Strata/issues/10996), the report behind that pull request.

**Measured on:** Radeon RX 9070 XT 16 GB at stock clocks and power limit, Core i7-11700K, 32 GB DDR4, CachyOS (Linux 7.3.8), ROCm 10.2.0, with the settings of the run profile above.

---

# Strata's own README

Everything from here on is upstream's text, unchanged. **Its downloads and installers give you the official Strata, without the changes described above.**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0, BF16 |
| **Meta** | INT4-Q4\_K (14.61 GiB) |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Ultra** | 47.22 GiB | Full quality (47 GiB VRAM + RAM) |
| **Strata Compact** | 35.53 GiB | Smaller setups (40 GiB VRAM + RAM) |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB) and **Vision** (1.62 GiB).

Starts on an 8 GiB graphics card with RAM or SSD overflow, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.38-windows-x64-setup.exe` · `Strata-0.2.38-linux-x86_64.AppImage` · `Strata-0.2.38-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/maxsun-logo-white.png"><img src="docs/media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

