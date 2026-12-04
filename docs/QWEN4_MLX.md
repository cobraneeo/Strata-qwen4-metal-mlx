# Qwen4-35B-A3B (MLX oQ4e-mtp) on Apple Silicon Metal

Native Apple Silicon Metal support for **`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`** without re-quantizing MLX affine tensors.

Strata reads the MLX affine block formats (`MX4_64`, `MX8_64`, `MX6_64`), the 4-bit group-32 PLE n-gram table (`mlx_q4_g32`), and the MTP draft layer directly after a lossless container pack into GGUF + Strata pack format.

---

## Model Geometry and Quantization Layout

Compiled engine geometry: **`STRATA_GEOMETRY=q4_lite`** ([`q4_lite.hpp`](../engine/include/strata/core/geometries/q4_lite.hpp)):

| Parameter | Value |
| --- | --- |
| Hidden dimension (`n_embd`) | `2048` |
| Layers (`n_layers`) | `40` (30 GDN + 10 QSA full-attention, `qsa_interval=4`) |
| Attention heads (`n_head` : `n_head_kv`) | `16 : 2`, `head_dim=256` |
| GDN heads (`ssm_k_heads` / `ssm_v_heads`) | `16` / `32`, `ssm_state_size=128` |
| Routed experts | `256` total, `8` active (`n_ff=512`, `n_ff_shexp=512`) |
| Hyper-connections (`hc` / `hc_lr`) | `4` / `256` |
| PLE n-gram heads | `16` (`ngram_size=3`, `PLE_HEAD_DIM=128`, row size `80 B`) |

Packed checkpoint tensor breakdown (`qwen4-35b-oq4e`):

| Component | Format / Type | Details | Size on disk |
| --- | --- | --- | --- |
| Routed experts (120 tensors) | `MX4_64` (type `50`, 4-bit affine g64, 36 B / 64 elems) | Main GGUF + `.experts` SSD-stream layout | 20 GiB main GGUF / 17 GiB `.experts` |
| Dense weights (251 tensors) | `MX8_64` (type `51`, 8-bit affine g64, 68 B / 64 elems) | Includes `token_embd.weight` and `output.weight` | (included in main GGUF & pack) |
| Dense weight (1 tensor) | `MX6_64` (type `52`, 6-bit affine g64, 52 B / 64 elems) | — | (included in main GGUF) |
| Norms, gates, shared tensors | `BF16` (404), `F32` (244), `F16` (1) | Zero-centered norms `+1.0f` folded (except `linear_attn.norm.weight`) | `772 MiB` `dense.bin` |
| PLE n-gram table | `mlx_q4_g32` (`PleFormat::MX4_32`, 80 B / row) | `160,003,584 x 128`, stored in F8/blob rows in `qwen4-35b-oq4e-ple.gguf` | 12 GiB |
| MTP draft layer | `BF16`, `F32`, `MX4_64` (31 tensors) | Raw zero-centered norms (`+1.0f` added at load by engine), fused `gate_up_proj` | 534 MiB |

---

## What Changed in the Codebase

### 1. Native MLX Affine Quantization (`MX4_64`, `MX8_64`, `MX6_64`)

Added GGML/Strata type IDs `50` (`MX4_64`), `51` (`MX8_64`), and `52` (`MX6_64`) — `QK = 64`, `UNIT = 16`, `BB = 36 / 68 / 52` bytes (2 B BF16 scale + 2 B BF16 bias + packed unsigned codes) — end to end across CPU reference/readers and Apple Metal kernels:

- **Core & CPU decoders:** [`ref_quant.h`](../engine/metal/src/ref_quant.h), [`ref_quant.cpp`](../engine/metal/src/ref_quant.cpp), [`gguf_reader.hpp`](../engine/include/strata/artifact/gguf_reader.hpp), [`native_expert.cpp`](../engine/src/kernels/cpu/native_expert.cpp), [`gguf_reader.py`](../terminal/tools/gguf_reader.py), [`strata_gguf_core.py`](../terminal/tools/strata_gguf_core.py)
- **Metal kernels (decode GEMV/MoE + prompt GEMM/MoE + MTP):** [`quant.metal`](../engine/metal/kernels/quant.metal), [`units.metal`](../engine/metal/kernels/units.metal), [`dense_mm.metal`](../engine/metal/kernels/dense_mm.metal), [`gemv.metal`](../engine/metal/kernels/gemv.metal), [`gemvu.metal`](../engine/metal/kernels/gemvu.metal), [`mma.metal`](../engine/metal/kernels/mma.metal), [`moe.metal`](../engine/metal/kernels/moe.metal), [`moe_mm.metal`](../engine/metal/kernels/moe_mm.metal), [`moeu.metal`](../engine/metal/kernels/moeu.metal), [`mtp_chain.metal`](../engine/metal/src/engine/msl/mtp_chain.metal)
- **Metal host & SSD streaming:** [`window.cpp`](../engine/metal/src/engine/window.cpp), [`prompt_chain.inc`](../engine/metal/src/engine/prompt_chain.inc), [`stream.cpp`](../engine/metal/src/engine/stream.cpp), [`iq_host.cpp`](../engine/metal/src/engine/iq_host.cpp), [`mmvq_host.cpp`](../engine/metal/src/engine/mmvq_host.cpp), [`metal_repack.py`](../engine/metal/tools/metal_repack.py), [`stream_experts.py`](../engine/metal/tools/stream_experts.py)
- **Prompt `dq_f16` grid fix (`window.cpp` / `prompt_chain.cpp`):** Updated `pg_unit` in [`window.cpp`](../engine/metal/src/engine/window.cpp#L3009-L3012) (and `unit_of` in [`prompt_chain.cpp`](../engine/metal/tests/prompt_chain.cpp#L53-L56)) to return `16` (matching `fmt<F>::UNIT = 16` in `quant.metal`) for `MX4_64`, `MX8_64`, `MX6_64`, and `NVFP4`. Previously `pg_unit` returned `32` for those types, launching only half the required threads in `prompt_chunk` (`prompt_tokens >= 64` with `STRATA_METAL_STREAM=1`) and leaving the upper half of every MLX dense weight matrix uninitialized. Also parameterized `prompt_chunk` QSA projections in `window.cpp` with `G_KV`, `G_IQR`, `G_ID`, and `G_QKV`.

### 2. PLE N-Gram Table (`mlx_q4_g32`) and MTP Draft Loader

- **PLE reader:** [`ngram.hpp`](../engine/include/strata/kernels/ngram.hpp) (`PLE_ROW_BYTES_MX4_32`) and [`ngram.cpp`](../engine/src/kernels/ngram.cpp) (`PleFormat::MX4_32`: decodes 4 blocks of 32 weights per 128-dim head = `80 B` per row using BF16 scale/bias + uint4 codes, reading prime constants from `qwen4exp.ple.*`).
- **MTP loader:** [`mtp.cpp`](../engine/src/core/mtp.cpp) supports `MX4_64` MTP expert tensors in addition to existing GGUF quant types.

### 3. Lossless MLX Packer & Official Qwen4 Chat Template

- **Packer:** [`mlx_qwen4_pack.py`](../terminal/tools/mlx_qwen4_pack.py) streams HuggingFace `safetensors` shards directly into `qwen4-35b-oq4e-main.gguf`, `qwen4-35b-oq4e-ple.gguf`, and `qwen4-35b-oq4e-mtp.gguf`:
  - Preserves affine `MX4_64` / `MX8_64` / `MX6_64` blocks natively without dequantize-requantize loss.
  - Reorders GDN V-heads (32 heads -> Strata tiled layout), sets `ssm_a = -exp(A_log)`, folds `+1.0f` into zero-centered norms (except `linear_attn.norm.weight` and MTP raw norms), and fuses MTP `gate_up_proj`.
  - Converts `tiktoken.model` into GPT-2/Qwen BPE vocabulary (`248,320` tokens, skipping 232 pruned multi-character phrase tokens from `merges` while preserving exact token ID slots).
- **Chat template:** [`chat_template_qwen4.jinja`](../terminal/serve/chat_template_qwen4.jinja) implements Qwen4's official `Qwen4ChatEncoder` format from `encoding_qwen4.py`:
  - Emits `"Reasoning effort is set to <low|high|xhigh|off>."` (default `high`, rather than Qwen3.8's `xhigh` overthinking paragraph).
  - Uses tight `<think>` and `<think></think>` delimiters with no padding newlines on generation and history turns, plus `<|im_start|>tool` message formatting.
  - `terminal/serve/chat_template.jinja` and default `flash_next` engine paths are left untouched.

---

## How to Build, Pack, and Run

### 1. Build the Metal Engine (`q4_lite`)

Requires macOS 15+ (macOS 26+ for MetalPerformancePrimitives prompt GEMMs), Apple Silicon, CMake, Ninja, and `metal-cpp` headers placed in `engine/third_party/metal-cpp`:

```sh
cmake -S engine -B engine/build-metal-q4-lite -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DMETAL_CPP_DIR="$PWD/engine/third_party/metal-cpp"

cmake --build engine/build-metal-q4-lite --target strata -j
```

Optional parity test binaries (`gemv_parity`, `dense_mm_parity`, `expert_parity`, `moe_mm_parity`, `geo_check`) can be built in the same build directory.

### 2. Pack `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`

Using a Python 3.10+ environment with `numpy` (and `jinja2` for serving):

```sh
OUT=packed-qwen4-35b-oq4e

# 1. Repack MLX safetensors -> main, ple, and mtp GGUFs
python terminal/tools/mlx_qwen4_pack.py --src Qwen4-35B-A3B-oQ4e-mtp --out "$OUT"

# 2. Build Strata native pack (dense.bin, index.txt, tokenizer/, native_experts.txt)
python terminal/tools/iq_pack.py --gguf "$OUT/qwen4-35b-oq4e-main.gguf" --out "$OUT/pack"

# 3. Build SSD-streaming coalesced expert layout (<gguf>.experts) and verify SHA-256
python engine/metal/tools/stream_experts.py --gguf "$OUT/qwen4-35b-oq4e-main.gguf" --verify

# 4. Wire MTP directory expected by --mtp
mkdir -p "$OUT/rt"
ln -sf qwen4-35b-oq4e-mtp.gguf "$OUT/mtp-q2_0.gguf"
```

Create a `40 x 256` identity expert profile (`$OUT/expert-profile.bin`) if one has not been collected yet (magic `0x50585253` / `'SRXP'`, version `1`, `nl=40`, `ne=256`, `top=256*40`, paired `layers` x `experts` ranking).

### 3. Configure and Launch (128k Context)

Example `strata-qwen4-35b-oq4e.json` (replace `<REPO_DIR>` with your clone path):

```json
{
  "exe": "<REPO_DIR>/engine/build-metal-q4-lite/strata",
  "args": [
    "--pack", "<REPO_DIR>/packed-qwen4-35b-oq4e/pack",
    "--native", "<REPO_DIR>/packed-qwen4-35b-oq4e/qwen4-35b-oq4e-main.gguf",
    "--ple-gguf", "<REPO_DIR>/packed-qwen4-35b-oq4e/qwen4-35b-oq4e-ple.gguf",
    "--mtp", "<REPO_DIR>/packed-qwen4-35b-oq4e/rt",
    "--expert-profile", "<REPO_DIR>/packed-qwen4-35b-oq4e/expert-profile.bin",
    "--expert-cache", "64",
    "--prefill", "auto",
    "--spec", "2",
    "--suffix-draft", "0",
    "--max-context", "131072",
    "--mmap-experts"
  ],
  "cwd": "<REPO_DIR>",
  "tokenizer": "<REPO_DIR>/packed-qwen4-35b-oq4e/pack/tokenizer",
  "model_name": "Qwen4-35B-A3B-oQ4e",
  "log": "<REPO_DIR>/packed-qwen4-35b-oq4e/strata.log",
  "lib_dirs": [],
  "port": 8095,
  "arch": "qwen4exp",
  "drafting": "mtp",
  "sampling": {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5
  },
  "reasoning_loop_recovery": "stop",
  "env": {
    "STRATA_METAL_STREAM": "1",
    "STRATA_METAL_DRAFT_VOCAB": "full",
    "STRATA_METAL_MTP_GGUF": "<REPO_DIR>/packed-qwen4-35b-oq4e/qwen4-35b-oq4e-mtp.gguf"
  }
}
```

Start the server:

```sh
python terminal/serve/server.py --engine strata --config strata-qwen4-35b-oq4e.json --host 127.0.0.1 --port 8095
```

---

## Verification and Measured Results

**Hardware & OS:** Apple M5 Pro, 24 GiB (`25.8 GB`) unified memory, macOS `27.2.1` (build `26B131`).

### Kernel & Chat Template Checks

- **Geometry & parity tests (all PASS):**
  - `geo_check`
  - `gemv_parity` (all dense shapes/types incl. `MX4_64`, `MX8_64`, `MX6_64`)
  - `dense_mm_parity` (all types incl. `MX4_64`, `MX8_64`, `MX6_64`)
  - `expert_parity` (`MX4_64`, `MX8_64`, `MX6_64`)
  - `moe_mm_parity` (`v1`/`v2`/`v3` for `MX4_64`/`MX8_64`, `v1`/`v2` for `MX6_64`, `v4` (`MS=2`) and `v6` (`MS=4`) for `MX4_64`)
- **Chat template:** [`chat_template_qwen4.jinja`](../terminal/serve/chat_template_qwen4.jinja) matches `Qwen4ChatEncoder.render_string()` character-for-character across 8 test cases (single-turn, `low`/`high`/`xhigh`/`off`, `enable_thinking=False`, system/multi-turn, `preserve_thinking=False`, multi-turn tool calls) and passes all 5 `ChatTemplate` capabilities (`supports_tools`, `supports_tool_calls`, `supports_system_role`, `supports_parallel_tool_calls`, `supports_preserve_reasoning`).

### End-to-End 128k Server Runs (`STRATA_METAL_STREAM=1`, `--spec 2`, MTP + PLE active)

| Run | Prompt tokens | Prefill speed | Decode speed | Reasoning / Total tokens | MTP drafts accepted | Finish |
| --- | --- | --- | --- | --- | --- | --- |
| Spanish 3-point explanation (`high`) | `93` | `88.3 tok/s` (`1.05 s`) | `17.1 tok/s` | `87` / `466` | `199 / 266` | `stop` |
| Python `AsyncTTLCache` review (`high`) | `358` | `239.1 tok/s` (`1.50 s`) | `14.3 tok/s` | `439` / `906` | `374 / 531` | `stop` |
| Multi-turn follow-up (`high`) | `580` (`558` cached + `22` new) | `18.5 tok/s` (tail) | `16.9 tok/s` | `139` / `218` | `94 / 123` | `stop` |
| Short explanation (`none` / thinking off) | `34` | `20.2 tok/s` | `17.9 tok/s` | `0` / `302` | `133 / 168` | `stop` |

---

## Scope and Limits

- **Apple Silicon Metal only:** CUDA, HIP, and SYCL backends were not modified for `MX4_64`, `MX8_64`, `MX6_64`, or `mlx_q4_g32`.
- **Text-only right now:** Vision weights in the MLX checkpoint are skipped by `mlx_qwen4_pack.py` and the vision encoder is not wired for this pack.
- **24 GiB Mac behavior:** Experts stream from SSD (`--mmap-experts`, `STRATA_METAL_STREAM=1`) with an `0.57 GB` / 320-slot expert arena when unified memory is tight; larger Macs can hold more experts in the arena.
