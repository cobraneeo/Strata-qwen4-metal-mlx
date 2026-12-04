#!/usr/bin/env python3
"""Losslessly pack an MLX Qwen4 MoE + PLE + MTP safetensors checkpoint into Strata GGUFs.

Writes three GGUF files into `--out`:
  1. `<prefix>-main.gguf`  architecture `qwen4exp` (`MX4_64` / `MX8_64` / `MX6_64` + BF16/F16/F32 FORM/norms + tokenizer)
  2. `<prefix>-ple.gguf`   `general.architecture=strata-ple`, `strata.ple.format=mlx_q4_g32` (160M rows x 80B)
  3. `<prefix>-mtp.gguf`   `qwen4exp-mtp` (un-shifted norms, BF16 dense/HC, fused MX4_64 experts)
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
from strata_gguf_core import (  # noqa: E402
    GGMLQuantizationType as QType,
    GGUFValueType as VType,
    pack_value,
)

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

BLOCK_BYTES = {
    int(QType.F32): (1, 4),
    int(QType.F16): (1, 2),
    int(QType.BF16): (1, 2),
    int(QType.I8): (1, 1),
    int(QType.MX4_64): (64, 36),
    int(QType.MX8_64): (64, 68),
    int(QType.MX6_64): (64, 52),
}


def align_up(n: int, a: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    return (n + a - 1) // a * a


def tensor_nbytes(shape_gguf: list[int], qtype: int) -> int:
    ne = 1
    for d in shape_gguf:
        ne *= int(d)
    be, bb = BLOCK_BYTES[int(qtype)]
    if shape_gguf[0] % be != 0:
        raise ValueError(f"dim0 {shape_gguf[0]} not divisible by block size {be} for qtype {qtype}")
    return (ne // be) * bb


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_streaming_gguf(
    out_path: Path,
    kvs: list[tuple[str, Any, VType, VType | None]],
    tensors: list[tuple[str, list[int], int, Callable[[Any], None]]],
) -> None:
    """Two-pass GGUF v3 writer that streams one tensor at a time directly to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".part")

    kv_blob = bytearray()
    for key, val, vtype, sub_type in kvs:
        kv_blob += pack_str(key)
        kv_blob += pack_value(val, vtype, sub_type=sub_type, add_vtype=True)

    # Compute exact relative offsets after header + kv + tensor directory.
    # Each tensor payload is aligned to 32 bytes.
    t_infos: list[tuple[str, list[int], int, int, int]] = []
    rel_off = 0
    for name, dims, qtype, _ in tensors:
        nb = tensor_nbytes(dims, qtype)
        t_infos.append((name, dims, qtype, nb, rel_off))
        rel_off += align_up(nb)

    dir_blob = bytearray()
    for name, dims, qtype, _, offset in t_infos:
        dir_blob += pack_str(name)
        dir_blob += struct.pack("<I", len(dims))
        for d in dims:
            dir_blob += struct.pack("<Q", int(d))
        dir_blob += struct.pack("<IQ", int(qtype), int(offset))

    head = struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs))
    meta_len = len(head) + len(kv_blob) + len(dir_blob)
    pad_hdr = align_up(meta_len) - meta_len
    data_start = meta_len + pad_hdr

    t0 = time.time()
    with open(tmp_path, "wb") as f:
        f.write(head)
        f.write(kv_blob)
        f.write(dir_blob)
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)

        for idx, (name, dims, qtype, writer_fn) in enumerate(tensors):
            expected_nb = t_infos[idx][3]
            start_pos = f.tell()
            writer_fn(f)
            wrote = f.tell() - start_pos
            if wrote != expected_nb:
                raise RuntimeError(f"{name}: wrote {wrote} bytes, expected {expected_nb}")
            pad = align_up(wrote) - wrote
            if pad:
                f.write(b"\x00" * pad)

        total_bytes = f.tell()
        assert total_bytes == data_start + rel_off
    tmp_path.replace(out_path)
    print(f"wrote {out_path} ({total_bytes / 1e9:.3f} GB, {len(tensors)} tensors) in {time.time() - t0:.1f}s", flush=True)


# -------------------------------------------------------------------------------------- safetensors reader
class SafetensorsStore:
    def __init__(self, model_dir: Path):
        self.dir = model_dir
        idx_file = model_dir / "model.safetensors.index.json"
        self.weight_map: dict[str, str] = json.loads(idx_file.read_text())["weight_map"]
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._files: dict[str, Any] = {}

    def _shard(self, shard_name: str):
        if shard_name not in self._files:
            f = open(self.dir / shard_name, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            self._headers[shard_name] = (8 + hlen, hdr)
            self._files[shard_name] = f
        return self._files[shard_name], self._headers[shard_name]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def meta(self, name: str) -> tuple[str, list[int]]:
        sh = self.weight_map[name]
        _, (_, hdr) = self._shard(sh)
        info = hdr[name]
        return info["dtype"], list(info["shape"])

    def read(self, name: str) -> np.ndarray:
        sh = self.weight_map[name]
        f, (base, hdr) = self._shard(sh)
        info = hdr[name]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        s0, s1 = info["data_offsets"]
        f.seek(base + s0)
        raw = f.read(s1 - s0)
        if dt == "U32":
            return np.frombuffer(raw, dtype="<u4").reshape(shape).copy()
        if dt == "BF16":
            return np.frombuffer(raw, dtype="<u2").reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype="<u2").reshape(shape).copy()
        if dt == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dt == "I64":
            return np.frombuffer(raw, dtype="<i8").reshape(shape).copy()
        raise ValueError(f"unsupported dtype {dt} for {name}")

    def close(self) -> None:
        for f in self._files.values():
            f.close()
        self._files.clear()


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return (u >> 16).astype("<u2")


# -------------------------------------------------------------------------------------- MLX affine helpers
def infer_mlx_quant(w_u32: np.ndarray, scales_u16: np.ndarray, in_features: int | None = None) -> tuple[int, int, int]:
    """Return (bits, group_size, in_features) from quantized MLX tensors."""
    n_groups = scales_u16.shape[-1]
    if in_features is not None:
        if in_features % n_groups != 0:
            raise ValueError(f"in_features={in_features} not divisible by n_groups={n_groups}")
        gs = in_features // n_groups
        bits = (w_u32.shape[-1] * 32) // in_features
        if gs in (32, 64, 128) and bits in (4, 6, 8) and w_u32.shape[-1] * 32 == in_features * bits:
            return bits, gs, in_features
        raise ValueError(f"unexpected MLX shape w={w_u32.shape} sc={scales_u16.shape} for in_features={in_features}")
    bits_x_gs = (w_u32.shape[-1] * 32) // n_groups
    for gs in (64, 128, 32):
        if bits_x_gs % gs == 0:
            bits = bits_x_gs // gs
            if bits in (4, 6, 8):
                return bits, gs, n_groups * gs
    raise ValueError(f"cannot infer (bits, gs) from weight={w_u32.shape} scales={scales_u16.shape}")


def dequantize_mlx(w_u32: np.ndarray, scales_u16: np.ndarray, biases_u16: np.ndarray, in_features: int | None = None) -> np.ndarray:
    """Dequantize MLX affine 4/6/8-bit g32/64/128 tensor to float32 of shape (*prefix, in_features)."""
    bits, gs, in_features = infer_mlx_quant(w_u32, scales_u16, in_features)
    prefix = w_u32.shape[:-1]
    n_groups = scales_u16.shape[-1]
    sc = bf16_u16_to_f32(scales_u16).reshape(*prefix, n_groups, 1)
    bi = bf16_u16_to_f32(biases_u16).reshape(*prefix, n_groups, 1)

    if bits == 8:
        codes = w_u32.view(np.uint8).reshape(*prefix, n_groups, gs).astype(np.float32)
    elif bits == 4:
        b = w_u32.view(np.uint8).reshape(*prefix, n_groups, gs // 2)
        codes = np.empty((*prefix, n_groups, gs), dtype=np.float32)
        codes[..., 0::2] = (b & 0x0F).astype(np.float32)
        codes[..., 1::2] = (b >> 4).astype(np.float32)
    elif bits == 6:
        w = w_u32.reshape(*prefix, n_groups, gs // 16, 3)
        w0 = w[..., 0].astype(np.uint64)
        w1 = w[..., 1].astype(np.uint64)
        w2 = w[..., 2].astype(np.uint64)
        lo = w0 | (w1 << 32)
        codes = np.empty((*prefix, n_groups, gs // 16, 16), dtype=np.float32)
        for j in range(10):
            codes[..., j] = ((lo >> (6 * j)) & 0x3F).astype(np.float32)
        codes[..., 10] = (((w[..., 1] >> 28) | ((w[..., 2] & 0x3) << 4)) & 0x3F).astype(np.float32)
        for j in range(11, 16):
            codes[..., j] = ((w[..., 2] >> (6 * (j - 11) + 2)) & 0x3F).astype(np.float32)
        codes = codes.reshape(*prefix, n_groups, gs)
    else:
        raise ValueError(bits)

    return (codes * sc + bi).reshape(*prefix, in_features)


def pack_mlx_to_mx64(w_u32: np.ndarray, scales_u16: np.ndarray, biases_u16: np.ndarray, in_features: int | None = None) -> tuple[int, np.ndarray]:
    """Losslessly pack MLX 4/6/8-bit (group_size 64 or 128) into MX4_64/MX6_64/MX8_64 raw uint8 bytes."""
    bits, gs, in_features = infer_mlx_quant(w_u32, scales_u16, in_features)
    prefix = w_u32.shape[:-1]
    if gs == 128:
        scales_u16 = np.repeat(scales_u16, 2, axis=-1)
        biases_u16 = np.repeat(biases_u16, 2, axis=-1)
        gs = 64
    elif gs != 64:
        raise ValueError(f"MX*_64 requires group_size 64 or 128, got {gs}")

    n_blk = in_features // 64
    q_bytes_per_blk = (64 * bits) // 8  # 32, 48, 64
    qtype = {4: int(QType.MX4_64), 6: int(QType.MX6_64), 8: int(QType.MX8_64)}[bits]

    sc_b = scales_u16.view(np.uint8).reshape(*prefix, n_blk, 2)
    bi_b = biases_u16.view(np.uint8).reshape(*prefix, n_blk, 2)
    qs_b = w_u32.view(np.uint8).reshape(*prefix, n_blk, q_bytes_per_blk)
    blk = np.concatenate([sc_b, bi_b, qs_b], axis=-1)  # (*prefix, n_blk, 4 + q_bytes_per_blk)
    return qtype, np.ascontiguousarray(blk)


def reorder_v_heads(arr: np.ndarray, axis: int, num_k_heads: int, num_v_heads: int, tail_dim: int) -> np.ndarray:
    """Reorder grouped [K, V_per_K, tail_dim] -> tiled [V_per_K, K, tail_dim] along `axis`."""
    shape = list(arr.shape)
    if axis < 0:
        axis += len(shape)
    num_v_per_k = num_v_heads // num_k_heads
    assert shape[axis] == num_v_heads * tail_dim
    new_shape = shape[:axis] + [num_k_heads, num_v_per_k, tail_dim] + shape[axis + 1:]
    x = arr.reshape(new_shape)
    x = np.swapaxes(x, axis, axis + 1)
    return np.ascontiguousarray(x.reshape(shape))


# -------------------------------------------------------------------------------------- Tokenizer
def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


USER_DEFINED_TOKENS = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"}


def build_tokenizer_kv(model_dir: Path, vocab_size: int) -> list[tuple[str, Any, VType, VType | None]]:
    b2u = bytes_to_unicode()
    mergeable_ranks: dict[bytes, int] = {}
    with open(model_dir / "tiktoken.model", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, rank_s = line.split(" ")
            raw = base64.b64decode(b64)
            mergeable_ranks[raw] = int(rank_s)

    n_base = len(mergeable_ranks)
    tc = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    added = {int(k): v["content"] for k, v in tc.get("added_tokens_decoder", {}).items()}

    tokens: list[str] = [""] * vocab_size
    token_types: list[int] = [1] * vocab_size
    by_rank: list[bytes] = [b""] * n_base
    for raw, r in mergeable_ranks.items():
        by_rank[r] = raw
        tokens[r] = "".join(b2u[b] for b in raw)
        token_types[r] = 1

    for tid in range(n_base, vocab_size):
        s = added.get(tid, f"<|reserved_token_{tid}|>")
        tokens[tid] = s
        token_types[tid] = 4 if s in USER_DEFINED_TOKENS else 3

    # Exact BPE merge reconstruction in ascending rank order
    merges: list[str] = []
    inf = 1 << 30
    for r, raw in enumerate(by_rank):
        if len(raw) < 2:
            continue
        parts = [bytes([b]) for b in raw]
        while len(parts) > 2:
            best_rank = inf
            best_pair = None
            for i in range(len(parts) - 1):
                merged = parts[i] + parts[i + 1]
                mr = mergeable_ranks.get(merged, inf)
                if mr < r and mr < best_rank:
                    best_rank = mr
                    best_pair = merged
            if best_pair is None:
                break
            nxt: list[bytes] = []
            i = 0
            while i < len(parts):
                if i + 1 < len(parts) and parts[i] + parts[i + 1] == best_pair:
                    nxt.append(best_pair)
                    i += 2
                else:
                    nxt.append(parts[i])
                    i += 1
            parts = nxt
        if len(parts) != 2:
            # Pruned multi-char phrase token (e.g. 232 phrase tokens in Qwen4's tiktoken.model without intermediate merges):
            # cannot be reached via pairwise BPE merges, so omit from merges while preserving its exact vocab ID slot.
            continue
        s0 = "".join(b2u[b] for b in parts[0])
        s1 = "".join(b2u[b] for b in parts[1])
        merges.append(f"{s0} {s1}")

    tpl_path = Path(__file__).resolve().parents[1] / "serve" / "chat_template_qwen4.jinja"
    chat_tpl = tpl_path.read_text(encoding="utf-8")

    return [
        ("tokenizer.ggml.model", "gpt2", VType.STRING, None),
        ("tokenizer.ggml.pre", "qwen35", VType.STRING, None),
        ("tokenizer.ggml.tokens", tokens, VType.ARRAY, VType.STRING),
        ("tokenizer.ggml.token_type", token_types, VType.ARRAY, VType.INT32),
        ("tokenizer.ggml.merges", merges, VType.ARRAY, VType.STRING),
        ("tokenizer.ggml.eos_token_id", 248046, VType.UINT32, None),
        ("tokenizer.ggml.padding_token_id", 248044, VType.UINT32, None),
        ("tokenizer.ggml.bos_token_id", 248044, VType.UINT32, None),
        ("tokenizer.ggml.add_bos_token", False, VType.BOOL, None),
        ("tokenizer.chat_template", chat_tpl, VType.STRING, None),
    ]


# -------------------------------------------------------------------------------------- Main pack
def load_linear_as_bf16(store: SafetensorsStore, prefix: str, in_features: int | None = None) -> np.ndarray:
    """Return raw uint16 BF16 view of shape (out_features, in_features) or 1D."""
    if store.has(prefix + ".scales"):
        w = store.read(prefix + ".weight")
        sc = store.read(prefix + ".scales")
        bi = store.read(prefix + ".biases")
        f = dequantize_mlx(w, sc, bi, in_features=in_features)
        return f32_to_bf16_u16(f)
    dt, _ = store.meta(prefix + ".weight")
    if dt != "BF16":
        raise ValueError(f"expected BF16 for {prefix}.weight, got {dt}")
    return store.read(prefix + ".weight")


def load_linear_as_mx64(store: SafetensorsStore, prefix: str, in_features: int | None = None) -> tuple[int, np.ndarray, list[int]]:
    """Return (ggml_type, uint8 packed array, gguf_shape=[in_features, ...])."""
    w = store.read(prefix + ".weight")
    sc = store.read(prefix + ".scales")
    bi = store.read(prefix + ".biases")
    qtype, blk = pack_mlx_to_mx64(w, sc, bi, in_features=in_features)
    in_features = blk.shape[-2] * 64
    out_dims = list(reversed(w.shape[:-1]))
    return qtype, blk, [in_features] + out_dims


def load_norm_f32(store: SafetensorsStore, key: str, add_one: bool) -> np.ndarray:
    dt, _ = store.meta(key)
    arr = store.read(key)
    f = bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)
    if add_one:
        f = f + np.float32(1.0)
    return np.ascontiguousarray(f, dtype="<f4")


def pack_main(store: SafetensorsStore, cfg: dict, out_path: Path) -> None:
    tc = cfg["text_config"]
    n_layers = tc["num_hidden_layers"]
    n_embd = tc["hidden_size"]
    vocab = tc["vocab_size"]
    n_head = tc["num_attention_heads"]
    n_kv = tc["num_key_value_heads"]
    hd = tc["head_dim"]
    n_exp = tc["num_experts"]
    n_ff = tc["moe_intermediate_size"]
    n_ff_sh = tc["shared_expert_intermediate_size"]
    hk = tc["linear_num_key_heads"]
    hv = tc["linear_num_value_heads"]
    sk_dim = tc["linear_key_head_dim"]
    sv_dim = tc["linear_value_head_dim"]
    conv_k = tc["linear_conv_kernel_dim"]
    hc = tc["hc_count"]
    hc_lr = tc["hc_lowrank"]
    hc_dim = hc * n_embd
    idx_qh = tc["indexer_n_heads"]
    idx_kd = tc["indexer_head_dim"]
    idx_top_k = tc["indexer_budget"]
    idx_ratio = tc["indexer_compress_ratio"]
    qsa_interval = tc["full_attention_interval"]
    conv_ch = 2 * hk * sk_dim + hv * sv_dim

    mults = [int(x) for x in store.read("language_model.model.layers.1.ple.ple_embedding.layer_multipliers").tolist()]
    offs = [int(x) for x in store.read("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets").tolist()]
    vocs = [int(x) for x in store.read("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").tolist()]

    p = "qwen4exp."
    kvs: list[tuple[str, Any, VType, VType | None]] = [
        ("general.architecture", "qwen4exp", VType.STRING, None),
        ("general.type", "model", VType.STRING, None),
        ("general.name", "Qwen4-35B-A3B-oQ4e", VType.STRING, None),
        ("general.quantization_version", 2, VType.UINT32, None),
        (p + "block_count", n_layers, VType.UINT32, None),
        (p + "context_length", 262144, VType.UINT32, None),
        (p + "embedding_length", n_embd, VType.UINT32, None),
        (p + "attention.head_count", n_head, VType.UINT32, None),
        (p + "attention.head_count_kv", n_kv, VType.UINT32, None),
        (p + "attention.key_length", hd, VType.UINT32, None),
        (p + "attention.value_length", hd, VType.UINT32, None),
        (p + "rope.dimension_count", int(hd * tc["partial_rotary_factor"]), VType.UINT32, None),
        (p + "rope.dimension_sections", list(tc["rope_parameters"]["mrope_section"]) + [0], VType.ARRAY, VType.INT32),
        (p + "rope.freq_base", float(tc["rope_parameters"]["rope_theta"]), VType.FLOAT32, None),
        (p + "attention.layer_norm_rms_epsilon", float(tc["rms_norm_eps"]), VType.FLOAT32, None),
        (p + "expert_count", n_exp, VType.UINT32, None),
        (p + "expert_used_count", tc["num_experts_per_tok"], VType.UINT32, None),
        (p + "expert_feed_forward_length", n_ff, VType.UINT32, None),
        (p + "expert_shared_feed_forward_length", n_ff_sh, VType.UINT32, None),
        (p + "ssm.conv_kernel", conv_k, VType.UINT32, None),
        (p + "ssm.state_size", sk_dim, VType.UINT32, None),
        (p + "ssm.group_count", hk, VType.UINT32, None),
        (p + "ssm.time_step_rank", hv, VType.UINT32, None),
        (p + "ssm.inner_size", hv * sv_dim, VType.UINT32, None),
        (p + "full_attention_interval", qsa_interval, VType.UINT32, None),
        (p + "hyper_connection.count", hc, VType.UINT32, None),
        (p + "hyper_connection.low_rank", hc_lr, VType.UINT32, None),
        (p + "attention.indexer.head_count", idx_qh, VType.UINT32, None),
        (p + "attention.indexer.key_length", idx_kd, VType.UINT32, None),
        (p + "attention.indexer.top_k", idx_top_k, VType.UINT32, None),
        (p + "attention.compress_ratios", [idx_ratio if l % qsa_interval == qsa_interval - 1 else 0 for l in range(n_layers)], VType.ARRAY, VType.INT32),
        (p + "ple.layers", [i - 1 for i in tc["ple_layer_ids"]], VType.ARRAY, VType.INT32),
        (p + "ple.ngram_size", tc["ngram_size"], VType.UINT32, None),
        (p + "ple.heads_per_ngram", tc["heads_per_ngram"], VType.UINT32, None),
        (p + "ple.conv_kernel", tc["ple_conv_kernel_size"], VType.UINT32, None),
        (p + "ple.eos_token_id", 248044, VType.UINT32, None),
        (p + "ple.image_token_id", int(cfg.get("image_token_id", 248056)), VType.UINT32, None),
        (p + "embedding_length_per_layer_input", tc["ple_embed_dim"] // (len(vocs)), VType.UINT32, None),
        (p + "ple.layer_multipliers", mults, VType.ARRAY, VType.UINT64),
        (p + "ple.head_offsets", offs, VType.ARRAY, VType.UINT64),
        (p + "ple.head_vocab_sizes", vocs, VType.ARRAY, VType.UINT64),
    ]
    kvs.extend(build_tokenizer_kv(store.dir, vocab))

    def mx64_qtype(prefix: str, in_features: int) -> int:
        w_dt, w_sh = store.meta(prefix + ".weight")
        _, sc_sh = store.meta(prefix + ".scales")
        gs = in_features // sc_sh[-1]
        bits = (w_sh[-1] * 32) // in_features
        if gs in (64, 128) and bits in (4, 6, 8):
            return {4: int(QType.MX4_64), 6: int(QType.MX6_64), 8: int(QType.MX8_64)}[bits]
        raise ValueError(f"cannot determine MX64 qtype for {prefix}: {w_sh}, {sc_sh}, in={in_features}")

    tensors: list[tuple[str, list[int], int, Callable[[Any], None]]] = []

    def add_mx64(gguf_name: str, src_prefix: str, shape_gguf: list[int], post_fn=None) -> None:
        in_f = shape_gguf[0]
        qt = mx64_qtype(src_prefix, in_f)
        def write_fn(f, _p=src_prefix, _in=in_f, _post=post_fn):
            qt2, blk, _ = load_linear_as_mx64(store, _p, in_features=_in)
            assert qt2 == qt
            if _post is not None:
                blk = _post(blk)
            f.write(np.ascontiguousarray(blk).tobytes())
        tensors.append((gguf_name, shape_gguf, qt, write_fn))

    def add_bf16(gguf_name: str, src_prefix: str, shape_gguf: list[int], post_fn=None) -> None:
        in_f = shape_gguf[0]
        def write_fn(f, _p=src_prefix, _in=in_f, _post=post_fn):
            arr = load_linear_as_bf16(store, _p, in_features=_in)
            if _post is not None:
                arr = _post(arr)
            f.write(np.ascontiguousarray(arr, dtype="<u2").tobytes())
        tensors.append((gguf_name, shape_gguf, int(QType.BF16), write_fn))

    def add_f32(gguf_name: str, shape_gguf: list[int], fn) -> None:
        tensors.append((gguf_name, shape_gguf, int(QType.F32), lambda f, _fn=fn: f.write(np.ascontiguousarray(_fn(), dtype="<f4").tobytes())))

    # Globals
    lm_m = "language_model.model."
    add_mx64("token_embd.weight", lm_m + "embed_tokens", [n_embd, vocab])
    add_mx64("output.weight", "language_model.lm_head", [n_embd, vocab])
    add_bf16("output_hc_down.weight", lm_m + "hyper_connection_mixer.input_mix_weight_down", [hc_dim, hc_lr])
    add_bf16("output_hc_up.weight", lm_m + "hyper_connection_mixer.input_mix_weight_up", [hc_lr, hc_dim])
    add_f32("output_hc_norm.weight", [hc_dim], lambda: load_norm_f32(store, lm_m + "hyper_connection_mixer.hc_norm.weight", True))

    # Layers
    def reorder_qkv(blk: np.ndarray) -> np.ndarray:
        qk = blk[: 2 * hk * sk_dim]
        v = blk[2 * hk * sk_dim :]
        v = reorder_v_heads(v, 0, hk, hv, sv_dim)
        return np.concatenate([qk, v], axis=0)

    def reorder_v_rows_blocks(blk: np.ndarray, dim_per_head: int) -> np.ndarray:
        return reorder_v_heads(blk, 0, hk, hv, dim_per_head)

    def reorder_out_proj(blk: np.ndarray) -> np.ndarray:
        # blk shape: (2048, 64_blocks, blk_bytes); hv=32 heads * 128 elems = 32 * 2 blocks
        n_rows, n_blks, bbytes = blk.shape
        x = blk.reshape(n_rows, hk, hv // hk, sv_dim // 64, bbytes)
        x = np.swapaxes(x, 1, 2)
        return np.ascontiguousarray(x.reshape(n_rows, n_blks, bbytes))

    for l in range(n_layers):
        lp = f"{lm_m}layers.{l}."
        gp = f"blk.{l}."

        # PLE on layer 1
        if l == 1:
            tensors.append((gp + "ple_conv1d.weight", [conv_k, hc_dim], int(QType.F16), lambda f, _lp=lp: (
                f.write(np.ascontiguousarray(bf16_u16_to_f32(store.read(_lp + "ple.conv1d.weight")).squeeze(-1), dtype=np.float16).tobytes())
            )))
            add_bf16(gp + "ple_key.weight", lp + "ple.key_proj", [n_embd, hc_dim])
            add_bf16(gp + "ple_value.weight", lp + "ple.value_proj", [n_embd, n_embd])
            add_f32(gp + "ple_norm_conv.weight", [hc_dim], lambda _lp=lp: load_norm_f32(store, _lp + "ple.norm_conv.weight", True))
            add_f32(gp + "ple_norm_key.weight", [hc_dim], lambda _lp=lp: load_norm_f32(store, _lp + "ple.norm_key.weight", True))
            add_f32(gp + "ple_norm_query.weight", [hc_dim], lambda _lp=lp: load_norm_f32(store, _lp + "ple.norm_query.weight", True))

        # Hyper-connections
        for tag, hname in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            hp = lp + hname + "."
            add_bf16(gp + f"hc_{tag}_down.weight", hp + "input_mix_weight_down", [hc_dim, hc_lr])
            add_bf16(gp + f"hc_{tag}_up.weight", hp + "input_mix_weight_up", [hc_lr, hc_dim])
            add_bf16(gp + f"hc_{tag}_inject.weight", hp + "block_inject_weight", [hc_dim, hc])
            add_f32(gp + f"hc_{tag}_norm.weight", [hc_dim], lambda _k=hp + "hc_norm.weight": load_norm_f32(store, _k, True))

        if (l % qsa_interval) != qsa_interval - 1:
            la = lp + "linear_attn."
            add_mx64(gp + "attn_qkv.weight", la + "in_proj_qkv", [n_embd, conv_ch], post_fn=reorder_qkv)
            add_mx64(gp + "attn_gate.weight", la + "in_proj_z", [n_embd, hv * sv_dim], post_fn=lambda b: reorder_v_rows_blocks(b, sv_dim))
            add_mx64(gp + "ssm_out.weight", la + "out_proj", [hv * sv_dim, n_embd], post_fn=reorder_out_proj)
            add_bf16(gp + "ssm_alpha.weight", la + "in_proj_a", [n_embd, hv], post_fn=lambda a: reorder_v_heads(a, 0, hk, hv, 1))
            add_bf16(gp + "ssm_beta.weight", la + "in_proj_b", [n_embd, hv], post_fn=lambda a: reorder_v_heads(a, 0, hk, hv, 1))

            def _conv(_la=la):
                arr = store.read(_la + "conv1d.weight")
                dt, _ = store.meta(_la + "conv1d.weight")
                f = (bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)).squeeze(-1)
                qk_part = f[: 2 * hk * sk_dim]
                v_part = reorder_v_heads(f[2 * hk * sk_dim :], 0, hk, hv, sv_dim)
                return np.concatenate([qk_part, v_part], axis=0)

            add_f32(gp + "ssm_conv1d.weight", [conv_k, conv_ch], _conv)
            add_f32(gp + "ssm_a", [hv], lambda _la=la: reorder_v_heads(-np.exp(load_norm_f32(store, _la + "A_log", False)), 0, hk, hv, 1))
            add_f32(gp + "ssm_dt.bias", [hv], lambda _la=la: reorder_v_heads(load_norm_f32(store, _la + "dt_bias", False), 0, hk, hv, 1))
            add_f32(gp + "ssm_norm.weight", [sv_dim], lambda _la=la: load_norm_f32(store, _la + "norm.weight", False))
        else:
            sa = lp + "self_attn."
            add_mx64(gp + "attn_q.weight", sa + "q_proj", [n_embd, 2 * n_head * hd])
            add_mx64(gp + "attn_k.weight", sa + "k_proj", [n_embd, n_kv * hd])
            add_mx64(gp + "attn_v.weight", sa + "v_proj", [n_embd, n_kv * hd])
            add_mx64(gp + "attn_output.weight", sa + "o_proj", [n_head * hd, n_embd])
            add_f32(gp + "attn_q_norm.weight", [hd], lambda _sa=sa: load_norm_f32(store, _sa + "q_norm.weight", True))
            add_f32(gp + "attn_k_norm.weight", [hd], lambda _sa=sa: load_norm_f32(store, _sa + "k_norm.weight", True))
            iq_rows = idx_qh * idx_kd
            tensors.append((gp + "indexer.q_proj.weight", [n_embd, iq_rows], int(QType.BF16), lambda f, _sa=sa, _r=iq_rows, _in=n_embd: (
                f.write(np.ascontiguousarray(load_linear_as_bf16(store, _sa + "indexer.index_qk_proj", in_features=_in)[:_r], dtype="<u2").tobytes())
            )))
            tensors.append((gp + "indexer.k_proj.weight", [n_embd, idx_kd], int(QType.BF16), lambda f, _sa=sa, _r=iq_rows, _in=n_embd: (
                f.write(np.ascontiguousarray(load_linear_as_bf16(store, _sa + "indexer.index_qk_proj", in_features=_in)[_r:], dtype="<u2").tobytes())
            )))
            add_f32(gp + "indexer.q_norm.weight", [idx_kd], lambda _sa=sa: load_norm_f32(store, _sa + "indexer.q_layernorm.weight", True))
            add_f32(gp + "indexer.k_norm.weight", [idx_kd], lambda _sa=sa: load_norm_f32(store, _sa + "indexer.k_layernorm.weight", True))

        # MoE
        mp = lp + "mlp."
        add_bf16(gp + "ffn_gate_inp.weight", mp + "gate", [n_embd, n_exp])
        add_bf16(gp + "ffn_gate_inp_shexp.weight", mp + "shared_expert_gate", [n_embd], post_fn=lambda a: a.reshape(-1))
        add_mx64(gp + "ffn_gate_shexp.weight", mp + "shared_expert.gate_proj", [n_embd, n_ff_sh])
        add_mx64(gp + "ffn_up_shexp.weight", mp + "shared_expert.up_proj", [n_embd, n_ff_sh])
        add_mx64(gp + "ffn_down_shexp.weight", mp + "shared_expert.down_proj", [n_ff_sh, n_embd])
        add_mx64(gp + "ffn_gate_exps.weight", mp + "switch_mlp.gate_proj", [n_embd, n_ff, n_exp])
        add_mx64(gp + "ffn_up_exps.weight", mp + "switch_mlp.up_proj", [n_embd, n_ff, n_exp])
        add_mx64(gp + "ffn_down_exps.weight", mp + "switch_mlp.down_proj", [n_ff, n_embd, n_exp])

    write_streaming_gguf(out_path, kvs, tensors)


def pack_ple(store: SafetensorsStore, cfg: dict, out_path: Path) -> None:
    tc = cfg["text_config"]
    n_shards = tc["split_ngram_parts"]
    ple_pre = "language_model.model.layers.1.ple.ple_embedding."
    mults = [int(x) for x in store.read(ple_pre + "layer_multipliers").tolist()]
    offs = [int(x) for x in store.read(ple_pre + "ngram_heads_offsets").tolist()]
    vocs = [int(x) for x in store.read(ple_pre + "ngram_heads_vocab_sizes").tolist()]

    total_rows = 0
    for s in range(n_shards):
        _, sh = store.meta(f"{ple_pre}ngram_embedding.shards.{s}.weight")
        total_rows += int(sh[0])

    kvs: list[tuple[str, Any, VType, VType | None]] = [
        ("general.architecture", "strata-ple", VType.STRING, None),
        ("general.name", "Qwen4-35B-A3B-oQ4e PLE", VType.STRING, None),
        ("strata.ple.format", "mlx_q4_g32", VType.STRING, None),
        ("ple.layer_multipliers", mults, VType.ARRAY, VType.UINT64),
        ("ple.head_offsets", offs, VType.ARRAY, VType.UINT64),
        ("ple.head_vocab_sizes", vocs, VType.ARRAY, VType.UINT64),
    ]

    def write_ple_table(f) -> None:
        for s in range(n_shards):
            sp = f"{ple_pre}ngram_embedding.shards.{s}"
            w = store.read(sp + ".weight")     # U32 (rows, 16) -> 4 groups x 16B
            sc = store.read(sp + ".scales")    # U16 (rows, 4)
            bi = store.read(sp + ".biases")    # U16 (rows, 4)
            rows = w.shape[0]
            blk = np.concatenate(
                [
                    sc.view(np.uint8).reshape(rows, 4, 2),
                    bi.view(np.uint8).reshape(rows, 4, 2),
                    w.view(np.uint8).reshape(rows, 4, 16),
                ],
                axis=-1,
            )
            f.write(np.ascontiguousarray(blk).tobytes())
            if (s + 1) % 32 == 0 or s + 1 == n_shards:
                print(f"  PLE shard {s + 1}/{n_shards}", flush=True)

    tensors = [("per_layer_token_embd.weight", [80, total_rows], int(QType.I8), write_ple_table)]
    write_streaming_gguf(out_path, kvs, tensors)


def pack_mtp(store: SafetensorsStore, cfg: dict, out_path: Path) -> None:
    tc = cfg["text_config"]
    n_embd = tc["hidden_size"]
    n_head = tc["num_attention_heads"]
    n_kv = tc["num_key_value_heads"]
    hd = tc["head_dim"]
    n_exp = tc["num_experts"]
    n_ff = tc["moe_intermediate_size"]
    n_ff_sh = tc["shared_expert_intermediate_size"]
    hc = tc["hc_count"]
    hc_lr = tc["hc_lowrank"]
    hc_dim = hc * n_embd
    idx_qh = tc["indexer_n_heads"]
    idx_kd = tc["indexer_head_dim"]

    kvs: list[tuple[str, Any, VType, VType | None]] = [
        ("general.architecture", "qwen4exp-mtp", VType.STRING, None),
        ("general.name", "Qwen4-35B-A3B-oQ4e MTP", VType.STRING, None),
        ("strata.mtp.source", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", VType.STRING, None),
        ("strata.mtp.expert_format", "MX4_64", VType.STRING, None),
    ]

    tensors: list[tuple[str, list[int], int, Callable[[Any], None]]] = []

    def add_norm(key: str, shape: list[int]) -> None:
        # window.cpp:mtp_load adds +1.0f at load time, so write raw zero-centered F32 weights here
        tensors.append((key, shape, int(QType.F32), lambda f, _k=key: f.write(load_norm_f32(store, _k, False).tobytes())))

    def add_bf16_mtp(gguf_name: str, prefix: str, shape: list[int]) -> None:
        in_f = shape[0]
        tensors.append((gguf_name, shape, int(QType.BF16), lambda f, _p=prefix, _in=in_f: f.write(np.ascontiguousarray(load_linear_as_bf16(store, _p, in_features=_in), dtype="<u2").tobytes())))

    add_norm("mtp.pre_fc_norm_embedding.weight", [n_embd])
    add_norm("mtp.pre_fc_norm_hidden.weight", [hc_dim])
    add_bf16_mtp("mtp.fc_embedding.weight", "mtp.fc_embedding", [n_embd, n_embd])
    add_bf16_mtp("mtp.fc_hidden.weight", "mtp.fc_hidden", [n_embd, n_embd])
    add_norm("mtp.hyper_connection_mixer.hc_norm.weight", [hc_dim])
    add_bf16_mtp("mtp.hyper_connection_mixer.input_mix_weight_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down", [hc_dim, hc_lr])
    add_bf16_mtp("mtp.hyper_connection_mixer.input_mix_weight_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up", [hc_lr, hc_dim])

    L = "mtp.layers.0."
    for hname in ("attn_hyper_connection", "mlp_hyper_connection"):
        hp = L + hname + "."
        add_norm(hp + "hc_norm.weight", [hc_dim])
        add_bf16_mtp(hp + "input_mix_weight_down.weight", hp + "input_mix_weight_down", [hc_dim, hc_lr])
        add_bf16_mtp(hp + "input_mix_weight_up.weight", hp + "input_mix_weight_up", [hc_lr, hc_dim])
        add_bf16_mtp(hp + "block_inject_weight.weight", hp + "block_inject_weight", [hc_dim, hc])

    sa = L + "self_attn."
    add_bf16_mtp(sa + "q_proj.weight", sa + "q_proj", [n_embd, 2 * n_head * hd])
    add_bf16_mtp(sa + "k_proj.weight", sa + "k_proj", [n_embd, n_kv * hd])
    add_bf16_mtp(sa + "v_proj.weight", sa + "v_proj", [n_embd, n_kv * hd])
    add_bf16_mtp(sa + "o_proj.weight", sa + "o_proj", [n_head * hd, n_embd])
    add_norm(sa + "q_norm.weight", [hd])
    add_norm(sa + "k_norm.weight", [hd])
    add_bf16_mtp(sa + "indexer.index_qk_proj.weight", sa + "indexer.index_qk_proj", [n_embd, (idx_qh + 1) * idx_kd])
    add_norm(sa + "indexer.q_layernorm.weight", [idx_kd])
    add_norm(sa + "indexer.k_layernorm.weight", [idx_kd])

    mp = L + "mlp."
    add_bf16_mtp(mp + "gate.weight", mp + "gate", [n_embd, n_exp])
    add_bf16_mtp(mp + "shared_expert_gate.weight", mp + "shared_expert_gate", [n_embd, 1])
    add_bf16_mtp(mp + "shared_expert.gate_proj.weight", mp + "shared_expert.gate_proj", [n_embd, n_ff_sh])
    add_bf16_mtp(mp + "shared_expert.up_proj.weight", mp + "shared_expert.up_proj", [n_embd, n_ff_sh])
    add_bf16_mtp(mp + "shared_expert.down_proj.weight", mp + "shared_expert.down_proj", [n_ff_sh, n_embd])

    # Fused gate_up_proj [n_exp, 2*n_ff, n_embd] + down_proj [n_exp, n_embd, n_ff]
    def write_mtp_gu(f) -> None:
        qt_g, g_blk, _ = load_linear_as_mx64(store, mp + "switch_mlp.gate_proj", in_features=n_embd)
        qt_u, u_blk, _ = load_linear_as_mx64(store, mp + "switch_mlp.up_proj", in_features=n_embd)
        assert qt_g == int(QType.MX4_64) and qt_u == int(QType.MX4_64)
        # both (n_exp, n_ff, n_blk, 36)
        fused = np.concatenate([g_blk, u_blk], axis=1)
        f.write(np.ascontiguousarray(fused).tobytes())

    def write_mtp_dn(f) -> None:
        qt, d_blk, _ = load_linear_as_mx64(store, mp + "switch_mlp.down_proj", in_features=n_ff)
        assert qt == int(QType.MX4_64)
        f.write(np.ascontiguousarray(d_blk).tobytes())

    tensors.append((mp + "experts.gate_up_proj", [n_embd, 2 * n_ff, n_exp], int(QType.MX4_64), write_mtp_gu))
    tensors.append((mp + "experts.down_proj", [n_ff, n_embd, n_exp], int(QType.MX4_64), write_mtp_dn))

    write_streaming_gguf(out_path, kvs, tensors)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help="MLX Qwen4-35B-A3B-oQ4e-mtp directory")
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument("--prefix", default="qwen4-35b-oq4e", help="output filename prefix")
    ap.add_argument("--only", choices=("all", "main", "ple", "mtp"), default="all")
    args = ap.parse_args()

    cfg = json.loads((args.src / "config.json").read_text(encoding="utf-8"))
    store = SafetensorsStore(args.src)
    try:
        if args.only in ("all", "main"):
            pack_main(store, cfg, args.out / f"{args.prefix}-main.gguf")
        if args.only in ("all", "ple"):
            pack_ple(store, cfg, args.out / f"{args.prefix}-ple.gguf")
        if args.only in ("all", "mtp"):
            pack_mtp(store, cfg, args.out / f"{args.prefix}-mtp.gguf")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
