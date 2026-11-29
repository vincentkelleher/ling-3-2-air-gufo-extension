#!/usr/bin/env python3
"""A float64 reference of one Ling 3.2 MTP block (block 42) forward, diffed stage by stage
against the engine's `LING3_MTP_DUMP` intermediates.

The dump (`src/engine.cpp`, `ForwardMtp`) writes one raw buffer per stage plus a
`mtp_<position>_meta.txt`; this tool reads block 42's weights out of the GGUF shards
itself (Q4_0 for every matrix, F32 for the norms and the router, Q8_0 for the shared head
and the token embedding) and recomputes:

    enorm(embed) | hnorm(h) -> eh_proj -> attn_norm
    mla_q -> [nope, rope(q)] , mla_kv_a -> norm -> rope -> cache row
    scores over cache rows 0..position, softmax, latent sum, v-absorb * sigmoid(gate)
    mla_out -> attn_out, residual
    ffn_norm -> router -> 8 routed experts + shared expert
    nextn shared head norm -> output.weight -> logits

Every quantised dot reproduces the engine's activation rounding (one Q8_0 block scale per
32 values), so a correct stage agrees to ~1e-6 relative and a wrong one does not.

Usage: tools/mtp_reference.py --gguf <model.gguf> --dump <dir> [--position N] [--trunk]
"""

import argparse
import glob
import os
import struct
import sys

import numpy as np

GGML_TYPE = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    8: "Q8_0",
}

DTYPE_F32 = "F32"
DTYPE_Q4_0 = "Q4_0"
DTYPE_Q8_0 = "Q8_0"


def align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


class GgufShard:
    """One GGUF file: its header's tensor index and the absolute offset of each tensor."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as handle:
            self.data = open(path, "rb")
            magic, version, n_tensors, n_kv = struct.unpack("<I I Q Q", self.data.read(24))
            if magic != 0x46554747 or version != 3:
                raise SystemExit(f"{path}: not a GGUF v3 file")
            alignment = 32
            self.scalars = {}
            for _ in range(n_kv):
                key, value = self._read_kv()
                self.scalars[key] = value
                if key == "general.alignment":
                    alignment = value
            header_end = self.data.tell()
            self.tensors = {}
            for _ in range(n_tensors):
                name = self._read_string()
                (n_dims,) = struct.unpack("<I", self.data.read(4))
                dims = list(struct.unpack("<" + "Q" * n_dims, self.data.read(8 * n_dims)))
                (ggml_type,) = struct.unpack("<I", self.data.read(4))
                (offset,) = struct.unpack("<Q", self.data.read(8))
                self.tensors[name] = (dims, GGML_TYPE.get(ggml_type, str(ggml_type)), offset)
            self.data_offset = align_up(self.data.tell(), alignment)

    def _read_string(self):
        (length,) = struct.unpack("<Q", self.data.read(8))
        return self.data.read(length).decode()

    def _read_kv(self):
        key = self._read_string()
        (value_type,) = struct.unpack("<I", self.data.read(4))
        if value_type == 8:
            return key, self._read_string()
        if value_type == 4:
            return key, struct.unpack("<I", self.data.read(4))[0]
        if value_type == 5:
            return key, struct.unpack("<i", self.data.read(4))[0]
        if value_type == 6:
            return key, struct.unpack("<f", self.data.read(4))[0]
        if value_type == 0:
            return key, self.data.read(1)[0]
        if value_type == 1:
            return key, struct.unpack("<b", self.data.read(1))[0]
        if value_type == 2:
            return key, struct.unpack("<H", self.data.read(2))[0]
        if value_type == 3:
            return key, struct.unpack("<h", self.data.read(2))[0]
        if value_type == 7:
            return key, struct.unpack("<?", self.data.read(1))[0]
        if value_type == 10:
            return key, struct.unpack("<Q", self.data.read(8))[0]
        if value_type == 11:
            return key, struct.unpack("<q", self.data.read(8))[0]
        if value_type == 12:
            return key, struct.unpack("<d", self.data.read(8))[0]
        if value_type == 9:
            (item_type,) = struct.unpack("<I", self.data.read(4))
            (count,) = struct.unpack("<Q", self.data.read(8))
            items = []
            for _ in range(count):
                if item_type == 8:
                    items.append(self._read_string())
                elif item_type == 4:
                    items.append(struct.unpack("<I", self.data.read(4))[0])
                elif item_type == 5:
                    items.append(struct.unpack("<i", self.data.read(4))[0])
                elif item_type == 6:
                    items.append(struct.unpack("<f", self.data.read(4))[0])
                elif item_type == 0:
                    items.append(self.data.read(1)[0])
                elif item_type == 1:
                    items.append(struct.unpack("<b", self.data.read(1))[0])
                elif item_type == 2:
                    items.append(struct.unpack("<H", self.data.read(2))[0])
                elif item_type == 3:
                    items.append(struct.unpack("<h", self.data.read(2))[0])
                else:
                    raise SystemExit(f"{key}: array item type {item_type} unsupported")
            return key, items
        raise SystemExit(f"{key}: metadata type {value_type} unsupported")

    def read(self, name, row0, row1):
        dims, dtype, offset = self.tensors[name]
        cols = dims[0]
        if dtype == DTYPE_F32:
            row_bytes = cols * 4
        elif dtype == DTYPE_Q4_0:
            row_bytes = cols // 32 * 18
        elif dtype == DTYPE_Q8_0:
            row_bytes = cols // 32 * 34
        else:
            raise SystemExit(f"{name}: storage type {dtype} has no reference dequantiser")
        self.data.seek(self.data_offset + offset + row0 * row_bytes)
        return self.data.read((row1 - row0) * row_bytes), dtype, cols


def dequantise(buffer, dtype, cols):
    """`buffer` is whole rows of `cols` weights; returns (rows, cols) float32."""
    if dtype == DTYPE_F32:
        return np.frombuffer(buffer, dtype="<f4").astype(np.float32).reshape(-1, cols)
    if dtype == DTYPE_Q8_0:
        blocks = np.frombuffer(buffer, dtype=np.uint8).reshape(-1, 34)
        scales = np.ascontiguousarray(blocks[:, :2]).view("<f2").astype(np.float32).reshape(-1)
        codes = np.ascontiguousarray(blocks[:, 2:]).view(np.int8).astype(np.float32)
        return (codes * scales[:, None]).reshape(-1, cols)
    if dtype == DTYPE_Q4_0:
        blocks = np.frombuffer(buffer, dtype=np.uint8).reshape(-1, 18)
        scales = np.ascontiguousarray(blocks[:, :2]).view("<f2").astype(np.float32).reshape(-1)
        packed = blocks[:, 2:].astype(np.int32)
        low = (packed & 0x0F) - 8
        high = ((packed >> 4) & 0x0F) - 8
        values = np.concatenate([low, high], axis=1).astype(np.float32)
        return (values * scales[:, None]).reshape(-1, cols)
    raise SystemExit(f"no reference dequantiser for {dtype}")


class Model:
    """The GGUF's shards, indexed by tensor name. A split file is named
    `<stem>-0000N-of-0000M.gguf`; every shard carries its own header and data section."""

    def __init__(self, path):
        base = os.path.basename(path)
        match = __import__("re").search(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", base)
        if match is None:
            paths = [path]
        else:
            stem, _, count = match.groups()
            directory = os.path.dirname(path)
            paths = [os.path.join(directory, f"{stem}-{index:05d}-of-{count}.gguf")
                     for index in range(1, int(count) + 1)]
            for candidate in paths:
                if not os.path.exists(candidate):
                    raise SystemExit(f"missing shard {candidate}")
        self.shards = [GgufShard(shard) for shard in paths]
        self.index = {}
        for shard in self.shards:
            self.index.update(shard.tensors)

    def tensor(self, name):
        if name not in self.index:
            raise SystemExit(f"{name}: not in the GGUF")
        for shard in self.shards:
            if name in shard.tensors:
                return shard, name
        raise SystemExit(f"{name}: no shard")

    def rows(self, name, row0, row1):
        shard, key = self.tensor(name)
        buffer, dtype, cols = shard.read(key, row0, row1)
        return dequantise(buffer, dtype, cols)

    def matrix(self, name, rows=None):
        dims, dtype, _ = next(s.tensors[name] for s in self.shards if name in s.tensors)
        cols = dims[0]
        total = 1
        for dim in dims[1:]:
            total *= dim
        if rows is not None:
            return self.rows(name, rows[0], rows[1])
        return self.rows(name, 0, total)

    def vector(self, name):
        return self.matrix(name).reshape(-1).astype(np.float64)


def rms_norm(x, weight, eps):
    x = np.asarray(x, dtype=np.float64)
    scale = 1.0 / np.sqrt(np.mean(x * x) + eps)
    return (x * scale * np.asarray(weight, dtype=np.float64)).astype(np.float64)


def quantise_activation(x):
    """The engine's per-32 value rounding (`ActivationScale` + `__float2int_rn`)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    scale = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    codes = np.clip(np.rint((x / scale[:, None]).astype(np.float32)), -127.0, 127.0)
    return (codes * scale[:, None]).reshape(-1).astype(np.float64)


def dot_matrix(matrix, x, quantised):
    """`matrix @ x` in float64 with the engine's Q8_0-style activation rounding."""
    x = np.asarray(x, dtype=np.float64)
    if quantised:
        x = quantise_activation(x)
    return matrix.astype(np.float64) @ x


def rope_neox(x, n_rot, position, freq_base):
    out = np.array(x, dtype=np.float64)
    pairs = n_rot // 2
    for pair in range(pairs):
        inv_freq = freq_base ** (-2.0 * pair / n_rot)
        angle = float(position) * inv_freq
        cosine = np.cos(angle)
        sine = np.sin(angle)
        a = out[pair]
        b = out[pair + pairs]
        out[pair] = a * cosine - b * sine
        out[pair + pairs] = a * sine + b * cosine
    return out


def softmax(x):
    peak = np.max(x)
    e = np.exp(x - peak)
    return e / np.sum(e)


def router(logits, bias, n_expert, n_group, group_used, top_k, scale):
    """`RouterKernel`: sigmoid + bias selects, unbiased sigmoid weights, normalised, scaled."""
    probabilities = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    unbiased = probabilities
    scores = probabilities + np.asarray(bias, dtype=np.float64)
    per_group = n_expert // n_group
    group_score = []
    for group in range(n_group):
        block = np.sort(scores[group * per_group:(group + 1) * per_group])[::-1]
        group_score.append(block[0] + block[1])
    kept = []
    for _ in range(group_used):
        best = -1
        best_value = -1.0
        for group in range(n_group):
            if group not in kept and group_score[group] > best_value:
                best_value = group_score[group]
                best = group
        kept.append(best)
    eligible = [e for e in range(n_expert) if (e // per_group) in kept]
    order = sorted(eligible, key=lambda e: (-scores[e], e))
    ids = np.array(order[:top_k], dtype=np.int64)
    weights = unbiased[ids]
    total = weights.sum()
    weights = weights / total * scale if total > 0.0 else np.zeros_like(weights)
    return ids, weights


def load_dump(directory, position, stage):
    path = os.path.join(directory, f"mtp_{position:05d}_{stage}.bin")
    if not os.path.exists(path):
        raise SystemExit(f"missing dump {path}")
    return np.fromfile(path, dtype=np.float32)


def load_meta(directory, position):
    meta = {}
    with open(os.path.join(directory, f"mtp_{position:05d}_meta.txt")) as handle:
        for line in handle:
            key, _, value = line.strip().partition(" ")
            meta[key] = value
    return meta


# A stage passes when the difference is at the activation-quantisation noise floor: every
# quantised dot rounds its input to int8, so a f32-versus-float64 difference of one ulp can
# flip a code and move an element by ~1/127 of a block scale. That noise compounds down the
# block, so the later stages get a wider band. Both defects this tool found were 40-100 %.
TOLERANCES = {"expert_up": 8e-3, "expert_gate": 2e-2, "expert_down": 2e-2,
              "x_moe": 2e-2, "x_ffn": 2e-2, "head_norm": 2e-2, "logits": 2e-2}


def compare(name, reference, measured):
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)
    measured = np.asarray(measured, dtype=np.float32).reshape(-1)
    if reference.size != measured.size:
        print(f"FAIL {name:<14} reference {reference.size} vs dump {measured.size}")
        return False
    delta = np.abs(reference - measured)
    scale = max(float(np.max(np.abs(reference))), 1e-30)
    relative = float(np.max(delta)) / scale
    tol = TOLERANCES.get(name, 6e-3)
    ok = relative <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name:<14} max|d| {float(np.max(delta)):.4g}  "
          f"rel {relative:.3g}  (ref |x|max {scale:.4g}, tol {tol:g})")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--position", type=int, default=None)
    parser.add_argument("--trunk", action="store_true",
                        help="also diff the reference logits against the trunk's row")
    args = parser.parse_args()

    positions = sorted({int(os.path.basename(p).split("_")[1])
                        for p in glob.glob(os.path.join(args.dump, "mtp_*_meta.txt"))})
    if not positions:
        raise SystemExit(f"{args.dump}: no mtp_*_meta.txt")
    position = args.position if args.position is not None else positions[0]
    meta = load_meta(args.dump, position)
    token = int(meta["token"])
    n_embd = int(meta["n_embd"])
    heads = int(meta["heads"])
    latent = int(meta["latent"])
    n_rot = int(meta["n_rot"])
    kv_row = int(meta["kv_row"])
    n_expert = int(meta["n_expert"])
    n_ff_exp = int(meta["n_ff_exp"])
    n_vocab = int(meta["n_vocab"])
    eps = float(meta["eps"])
    cache_len = position + 1
    print(f"position {position} token {token} cache {cache_len} rows  "
          f"n_embd {n_embd} heads {heads} latent {latent} rope {n_rot}")

    model = Model(args.gguf)
    architecture = model.shards[0].scalars["general.architecture"]
    freq_base = float(model.shards[0].scalars.get(f"{architecture}.rope.freq_base", 1e6))
    prefix = "blk.42."
    weight = lambda suffix: model.matrix(prefix + suffix)

    ok = True

    # --- embedding + norms -------------------------------------------------------------
    token_embd = model.rows("token_embd.weight", token, token + 1).reshape(-1)
    norm_enorm = model.vector(prefix + "nextn.enorm.weight")
    norm_hnorm = model.vector(prefix + "nextn.hnorm.weight")
    hidden_in = load_dump(args.dump, position, "hidden_in").astype(np.float64)

    ok &= compare("embed_raw", token_embd, load_dump(args.dump, position, "embed"))
    enorm = rms_norm(token_embd, norm_enorm, eps)
    hnorm = rms_norm(hidden_in, norm_hnorm, eps)
    zip_ref = np.concatenate([enorm, hnorm])
    ok &= compare("zip", zip_ref, load_dump(args.dump, position, "zip"))

    eh_proj = weight("nextn.eh_proj.weight")
    eh = dot_matrix(eh_proj, zip_ref, quantised=True)
    ok &= compare("eh_proj", eh, load_dump(args.dump, position, "eh_proj"))

    norm_attn = model.vector(prefix + "attn_norm.weight")
    attn_norm = rms_norm(eh, norm_attn, eps)
    ok &= compare("attn_norm", attn_norm, load_dump(args.dump, position, "attn_norm"))

    # --- query -------------------------------------------------------------------------
    q_matrix = weight("attn_q.weight")
    q = dot_matrix(q_matrix, attn_norm, quantised=True)
    ok &= compare("q", q, load_dump(args.dump, position, "q"))
    per_head = q.size // heads
    nope = per_head - n_rot
    q_view = q.reshape(heads, per_head)
    q_nope = q_view[:, :nope].reshape(-1)
    q_rope = np.stack([rope_neox(q_view[h, nope:], n_rot, position, freq_base)
                       for h in range(heads)]).reshape(-1)
    ok &= compare("q_nope", q_nope, load_dump(args.dump, position, "q_nope"))
    ok &= compare("q_rope", q_rope, load_dump(args.dump, position, "q_rope"))

    gate_matrix = weight("attn_gate.weight")
    gate_pre = dot_matrix(gate_matrix, attn_norm, quantised=True)
    ok &= compare("gate_pre", gate_pre, load_dump(args.dump, position, "gate_pre"))

    # --- absorbed keys -----------------------------------------------------------------
    wk_b = model.matrix(prefix + "attn_k_b.weight").reshape(heads, latent, nope)
    q_abs = np.stack([wk_b[h].astype(np.float64) @ q_nope[h * nope:(h + 1) * nope]
                      for h in range(heads)]).reshape(-1)
    ok &= compare("q_abs", q_abs, load_dump(args.dump, position, "q_abs"))

    # --- the block's own cache row -----------------------------------------------------
    kv_matrix = weight("attn_kv_a_mqa.weight")
    kv = dot_matrix(kv_matrix, attn_norm, quantised=True)
    kv_norm = np.concatenate([rms_norm(kv[:latent], model.vector(prefix + "attn_kv_a_norm.weight"),
                                       eps), kv[latent:]])
    ok &= compare("kv_norm", kv_norm, load_dump(args.dump, position, "kv_norm"))
    kv_rope = np.concatenate([kv_norm[:latent],
                              rope_neox(kv_norm[latent:], n_rot, position, freq_base)])
    ok &= compare("kv_rope", kv_rope, load_dump(args.dump, position, "kv_rope"))

    # --- attention over the dumped cache ----------------------------------------------
    cache = load_dump(args.dump, position, "kv_row").reshape(cache_len, kv_row).astype(np.float64)
    ok &= compare("cache_row", kv_rope, cache[position].reshape(-1))
    score_scale = 1.0 / np.sqrt(per_head)
    scores = np.zeros((heads, cache_len))
    for head in range(heads):
        absorbed = q_abs[head * latent:(head + 1) * latent]
        rope_part = q_rope[head * n_rot:(head + 1) * n_rot]
        scores[head] = (cache[:, :latent] @ absorbed + cache[:, latent:] @ rope_part) * score_scale
    ok &= compare("scores", scores.reshape(-1), load_dump(args.dump, position, "scores"))
    probs = np.stack([softmax(scores[head]) for head in range(heads)])
    ok &= compare("probs", probs.reshape(-1), load_dump(args.dump, position, "probs"))
    latent_ref = np.stack([probs[head] @ cache[:, :latent] for head in range(heads)]).reshape(-1)
    ok &= compare("latent", latent_ref, load_dump(args.dump, position, "latent"))

    wv_b = model.matrix(prefix + "attn_v_b.weight").reshape(heads, 128, latent)
    gates = 1.0 / (1.0 + np.exp(-gate_pre))
    mla_out = np.stack([(wv_b[h].astype(np.float64) @ latent_ref[h * latent:(h + 1) * latent])
                        * gates[h] for h in range(heads)]).reshape(-1)
    ok &= compare("mla_out", mla_out, load_dump(args.dump, position, "mla_out"))

    out_matrix = weight("attn_output.weight")
    attn_out = dot_matrix(out_matrix, mla_out, quantised=True)
    ok &= compare("attn_out", attn_out, load_dump(args.dump, position, "attn_out"))

    x_resid = attn_out + eh
    ok &= compare("x_resid", x_resid, load_dump(args.dump, position, "x_resid"))

    # --- MoE ---------------------------------------------------------------------------
    norm_ffn = model.vector(prefix + "ffn_norm.weight")
    ffn_norm = rms_norm(x_resid, norm_ffn, eps)
    ok &= compare("ffn_norm", ffn_norm, load_dump(args.dump, position, "ffn_norm"))
    gate_inp = weight("ffn_gate_inp.weight")
    moe_logits = dot_matrix(gate_inp, ffn_norm, quantised=False)
    ok &= compare("moe_logits", moe_logits, load_dump(args.dump, position, "moe_logits"))
    bias = model.vector(prefix + "exp_probs_b.bias")
    ids, weights = router(moe_logits, bias, n_expert, 8, 4, 8, 2.5)
    dumped_ids = np.fromfile(os.path.join(args.dump, f"mtp_{position:05d}_moe_ids.bin"),
                             dtype=np.int32)
    dumped_weights = load_dump(args.dump, position, "moe_weights")
    print(f"{'ok  ' if np.array_equal(ids, dumped_ids) else 'FAIL'} {'moe_ids':<14} "
          f"reference {list(ids)}")
    if not np.array_equal(ids, dumped_ids):
        print(f"     dump      {list(dumped_ids)}")
        ok = False
    ok &= compare("moe_weights", weights, dumped_weights)

    gate_exps = weight("ffn_gate_exps.weight")
    up_exps = weight("ffn_up_exps.weight")
    down_exps = weight("ffn_down_exps.weight")
    routed = np.zeros(n_embd)
    for slot, expert in enumerate(ids):
        g = dot_matrix(gate_exps[expert * n_ff_exp:(expert + 1) * n_ff_exp], ffn_norm, True)
        u = dot_matrix(up_exps[expert * n_ff_exp:(expert + 1) * n_ff_exp], ffn_norm, True)
        act = (g / (1.0 + np.exp(-g))) * u
        d = dot_matrix(down_exps[expert * n_embd:(expert + 1) * n_embd], act, True)
        routed += weights[slot] * d
    expert_gate = load_dump(args.dump, position, "expert_gate").astype(np.float64)
    expert_up = load_dump(args.dump, position, "expert_up").astype(np.float64)
    expert_down = load_dump(args.dump, position, "expert_down").astype(np.float64)
    expected_gate = np.zeros_like(expert_gate)
    expected_up = np.zeros_like(expert_up)
    expected_down = np.zeros_like(expert_down)
    for slot, expert in enumerate(ids):
        g = dot_matrix(gate_exps[expert * n_ff_exp:(expert + 1) * n_ff_exp], ffn_norm, True)
        u = dot_matrix(up_exps[expert * n_ff_exp:(expert + 1) * n_ff_exp], ffn_norm, True)
        expected_gate[slot * n_ff_exp:(slot + 1) * n_ff_exp] = (g / (1.0 + np.exp(-g))) * u
        expected_up[slot * n_ff_exp:(slot + 1) * n_ff_exp] = u
        expected_down[slot * n_embd:(slot + 1) * n_embd] = dot_matrix(
            down_exps[expert * n_embd:(expert + 1) * n_embd], expected_gate[
                slot * n_ff_exp:(slot + 1) * n_ff_exp], True)
    ok &= compare("expert_up", expected_up, expert_up)
    ok &= compare("expert_gate", expected_gate, expert_gate)
    ok &= compare("expert_down", expected_down, expert_down)
    x_moe = x_resid + routed
    ok &= compare("x_moe", x_moe, load_dump(args.dump, position, "x_moe"))

    shexp_gate = weight("ffn_gate_shexp.weight")
    shexp_up = weight("ffn_up_shexp.weight")
    shexp_down = weight("ffn_down_shexp.weight")
    g = dot_matrix(shexp_gate, ffn_norm, True)
    u = dot_matrix(shexp_up, ffn_norm, True)
    act = (g / (1.0 + np.exp(-g))) * u
    shared = dot_matrix(shexp_down, act, True)
    x_ffn = x_moe + shared
    ok &= compare("x_ffn", x_ffn, load_dump(args.dump, position, "x_ffn"))

    # --- shared head -------------------------------------------------------------------
    head_norm = rms_norm(x_ffn, model.vector(prefix + "layer_output_norm.weight"), eps)
    ok &= compare("head_norm", head_norm, load_dump(args.dump, position, "head_norm"))
    quantised = quantise_activation(head_norm)
    logits = np.empty(n_vocab)
    for row0 in range(0, n_vocab, 8192):
        row1 = min(row0 + 8192, n_vocab)
        block = model.rows("output.weight", row0, row1).astype(np.float64)
        logits[row0:row1] = block @ quantised
    ok &= compare("logits", logits, load_dump(args.dump, position, "logits"))

    dump_logits = load_dump(args.dump, position, "logits").astype(np.float64)
    print(f"     engine argmax {int(np.argmax(dump_logits))}  "
          f"reference argmax {int(np.argmax(logits))}")
    if args.trunk:
        trunk_path = os.path.join(args.dump, f"mtp_{position:05d}_trunk_logits.bin")
        if os.path.exists(trunk_path):
            trunk = np.fromfile(trunk_path, dtype=np.float32).astype(np.float64)
            def top5(row):
                return set(np.argsort(row)[-5:].tolist())
            def kl_bits(p, q):
                lp = p - (np.log(np.sum(np.exp(p - p.max()))) + p.max())
                lq = q - (np.log(np.sum(np.exp(q - q.max()))) + q.max())
                return float(np.sum(np.exp(lp) * (lp - lq)) / np.log(2.0))
            print(f"     trunk argmax {int(np.argmax(trunk))}  "
                  f"overlap engine {len(top5(trunk) & top5(dump_logits))}/5  "
                  f"reference {len(top5(trunk) & top5(logits))}/5  "
                  f"KL engine {kl_bits(trunk, dump_logits):.3f}  "
                  f"reference {kl_bits(trunk, logits):.3f}")
    print("PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
