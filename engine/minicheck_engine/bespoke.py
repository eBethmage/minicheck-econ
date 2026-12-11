"""Bespoke-MiniCheck-7B on a Mac, in full precision (bf16) or with 8-bit weights.

The scoring logic follows minicheck.inference.LLMCheck from the official MiniCheck code
https://github.com/Liyan06/MiniCheck (commit b58b9fa), Copyright (c) Liyan Tang, Philippe Laban,
Greg Durrett, Apache License 2.0 (see licenses/MiniCheck-code-Apache-2.0.txt), which runs the model
with vLLM on an NVIDIA GPU.

Unchanged from the original: the system and user prompt, the chat template, sentence splitting,
chunks of up to 32,468 tokens, the probability of "Yes" summed over the 5 most likely next tokens,
and, for claims with several sentences, the minimum over sentences of the maximum over chunks.
Changed: vLLM does not run on a Mac, so the InternLM2 network is computed here with PyTorch on the
Mac's GPU, from the model's own weights (no code from the model repository is executed).
Rotary position embeddings use the same fixed base as vLLM. When the weights do not fit in memory,
they are read from disk one layer at a time, which gives the same numbers, only slower.
An empty text gives 0.0, as for the other models.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Iterator, List, Sequence, Tuple

SYSTEM_PROMPT = (
    "Determine whether the provided claim is consistent with the corresponding document. "
    "Consistency in this context implies that all information presented in the claim is substantiated "
    "by the document. If not, it should be considered inconsistent. Please assess the claim's consistency "
    'with the document by responding with either "Yes" or "No".'
)
USER_PROMPT = "Document: [DOCUMENT]\nClaim: [CLAIM]"
MAX_MODEL_LEN = 32768
CHUNK_SIZE = MAX_MODEL_LEN - 300  # tokens; the original reserves 300 tokens for the prompt and claim
TOP_LOGPROBS = 5
GROUP_SIZE = 64  # 8-bit weights: one scale per 64 weights
LAYER_TENSORS = (
    "attention_norm.weight",
    "attention.wqkv.weight",
    "attention.wo.weight",
    "ffn_norm.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
)
TOKENS_PER_BATCH = 24_000  # prompts are run through each layer together, up to this many tokens
# How the original (vLLM) runs the model. Kept as switches so the choice can be re-checked against it.
ROPE_LIKE_VLLM = True  # vLLM: scaled rotary base for all positions; Hugging Face: unscaled below 32,768 tokens
DOUBLE_BOS = True  # vLLM: the chat template starts with <s> and the tokenizer adds another


def build_prompt(document: str, claim: str) -> str:
    """The chat-formatted prompt, as tokenizer.apply_chat_template builds it in the original."""
    user = USER_PROMPT.replace("[DOCUMENT]", document).replace("[CLAIM]", claim)
    return (
        "<s><|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n"
        "<|im_start|>user\n" + user + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def total_memory_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


# -- 8-bit weights ------------------------------------------------------------------------


def quantize_8bit(w):
    """Symmetric 8-bit, one float16 scale per GROUP_SIZE consecutive input weights."""
    import torch

    out_f, in_f = w.shape
    g = w.float().reshape(out_f, in_f // GROUP_SIZE, GROUP_SIZE)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    scale = scale.to(torch.float16)
    q = torch.round(g / scale.float()).clamp(-127, 127).to(torch.int8)
    return q.reshape(out_f, in_f), scale.squeeze(-1)


def dequantize_8bit(q, scale, dtype):
    import torch

    out_f, in_f = q.shape
    w = q.to(torch.float32).reshape(out_f, in_f // GROUP_SIZE, GROUP_SIZE) * scale.to(torch.float32).unsqueeze(-1)
    return w.reshape(out_f, in_f).to(dtype)


# -- the network ---------------------------------------------------------------------------


class InternLM2:
    """The InternLM2 network of Bespoke-MiniCheck-7B, computing only the next-token log-probabilities."""

    def __init__(self, path: str, device: str, resident: bool | None = None) -> None:
        import torch
        from safetensors import safe_open

        self.torch = torch
        self.device = device
        self.dtype = torch.bfloat16
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.n_layers = cfg["num_hidden_layers"]
        self.hidden = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = self.hidden // self.n_heads
        self.eps = cfg["rms_norm_eps"]
        self.quantized = bool(cfg.get("minicheck_local_8bit"))

        # vLLM's "dynamic" rope scaling uses one fixed, scaled base for every position.
        base = float(cfg["rope_theta"])
        scaling = cfg.get("rope_scaling") or {}
        if scaling.get("type") == "dynamic" and ROPE_LIKE_VLLM:
            factor = float(scaling["factor"])
            max_pos = cfg["max_position_embeddings"]
            max_len = max_pos * factor
            base = base * ((factor * max_len / max_pos) - (factor - 1)) ** (self.head_dim / (self.head_dim - 2))
        self.inv_freq = 1.0 / (base ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64).float() / self.head_dim))

        with open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        self._files = {name: os.path.join(path, fn) for name, fn in weight_map.items()}
        self._handles: Dict[str, object] = {}
        self._safe_open = safe_open

        weight_bytes = sum(os.path.getsize(p) for p in set(self._files.values()))
        self.resident = weight_bytes < 0.6 * total_memory_bytes() if resident is None else resident

        self.embed = self._get("model.tok_embeddings.weight", device="cpu")  # rows are looked up on the CPU
        self.norm = self._get("model.norm.weight")
        self._layers = [self._load_layer(i) for i in range(self.n_layers)] if self.resident else None
        self._output = self._get("output.weight") if self.resident else None

    # weights

    def _raw(self, name: str):
        fn = self._files[name]
        if fn not in self._handles:
            self._handles[fn] = self._safe_open(fn, framework="pt", device="cpu")
        return self._handles[fn].get_tensor(name)

    def _get(self, name: str, device: str | None = None):
        device = device or self.device
        if self.quantized and name + ".q8" in self._files:
            q = self._raw(name + ".q8").to(device)
            s = self._raw(name + ".scale").to(device)
            if self.resident and device != "cpu" and name != "output.weight":
                return (q, s)  # kept 8-bit in memory; expanded per use
            return dequantize_8bit(q, s, self.dtype)
        return self._raw(name).to(device=device, dtype=self.dtype)

    def _load_layer(self, i: int) -> dict:
        return {t: self._get(f"model.layers.{i}.{t}") for t in LAYER_TENSORS}

    def _w(self, layer: dict, key: str):
        w = layer[key]
        if isinstance(w, tuple):
            return dequantize_8bit(w[0], w[1], self.dtype)
        return w

    # pieces

    def _rms_norm(self, x, weight):
        x32 = x.float()
        x32 = x32 * self.torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return weight * x32.to(self.dtype)

    def _rope(self, x, positions):
        torch = self.torch
        freqs = positions.float()[:, None] * self.inv_freq.to(positions.device)[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(self.dtype)[:, None, :]
        sin = emb.sin().to(self.dtype)[:, None, :]
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin

    def _attention(self, q, k, v, causal: bool):
        """q: [Lq, H, D]; k, v: [Lk, KV, D]. Softmax in float32. Returns [Lq, H*D]."""
        torch = self.torch
        F = torch.nn.functional
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        qh = q.transpose(0, 1).float().unsqueeze(0)  # [1, H, Lq, D]
        kh = k.transpose(0, 1).float().unsqueeze(0)
        vh = v.transpose(0, 1).float().unsqueeze(0)
        lq, lk = q.shape[0], k.shape[0]
        if not causal:
            out = F.scaled_dot_product_attention(qh, kh, vh)
        else:
            block = 1024 if lk > 2048 else lq
            parts = []
            for start in range(0, lq, block):
                end = min(start + block, lq)
                offset = lk - lq  # queries are the last lq positions
                qpos = torch.arange(start + offset, end + offset, device=q.device)
                kpos = torch.arange(0, end + offset, device=q.device)
                mask = kpos[None, :] <= qpos[:, None]
                parts.append(
                    F.scaled_dot_product_attention(
                        qh[:, :, start:end], kh[:, :, : end + offset], vh[:, :, : end + offset], attn_mask=mask
                    )
                )
            out = torch.cat(parts, dim=2)
        return out.squeeze(0).transpose(0, 1).reshape(lq, -1).to(self.dtype)

    def _layer(self, h, layer: dict, positions, last_only: bool, past=None, keep_kv: bool = False, kv_only: bool = False):
        """One transformer layer for the tokens in h (at the given positions).
        past: keys and values of the tokens before them (a shared document prefix), or None.
        keep_kv: also return this layer's keys and values for these tokens, for later tokens.
        kv_only: only those keys and values are needed (the prefix in the last layer)."""
        n = h.shape[0]
        x = self._rms_norm(h, layer["attention_norm.weight"])
        qkv = (x @ self._w(layer, "attention.wqkv.weight").T).view(n, self.n_kv, self.n_heads // self.n_kv + 2, self.head_dim)
        q = qkv[:, :, :-2, :].reshape(n, self.n_heads, self.head_dim)
        k = self._rope(qkv[:, :, -2, :], positions)
        v = qkv[:, :, -1, :]
        kv = (k, v) if keep_kv else None
        if kv_only:
            return None, kv
        if past is not None:
            k = self.torch.cat((past[0], k), dim=0)
            v = self.torch.cat((past[1], v), dim=0)
        if last_only:
            q = self._rope(q[-1:], positions[-1:])
            h = h[-1:]
            attn = self._attention(q, k, v, causal=False)
        else:
            q = self._rope(q, positions)
            attn = self._attention(q, k, v, causal=True)
        h = h + attn @ self._w(layer, "attention.wo.weight").T
        x = self._rms_norm(h, layer["ffn_norm.weight"])
        gate = self.torch.nn.functional.silu(x @ self._w(layer, "feed_forward.w1.weight").T)
        up = x @ self._w(layer, "feed_forward.w3.weight").T
        h = h + (gate * up) @ self._w(layer, "feed_forward.w2.weight").T
        return (h, kv) if keep_kv else h

    def next_token_logprobs(self, groups: List[Tuple[List[int], List[List[int]]]]):
        """Log-probabilities (float32, on the CPU) of the next token after each prefix + suffix.

        groups: (prefix, [suffix, ...]) token lists. The prefix (the prompt up to the document's end,
        shared by all claims checked against it) is computed once; each suffix attends to it, which is
        the same computation as running every full sequence (vLLM calls this prefix caching).
        Returns [number of suffixes, vocab], in order."""
        torch = self.torch
        dev = self.device

        def embed(ids):
            return self.embed[torch.tensor(ids, dtype=torch.long)].to(dev)

        with torch.inference_mode():
            pre = [embed(pfx) if pfx else None for pfx, _ in groups]
            suf = [[embed(x) for x in sfx] for _, sfx in groups]
            pre_pos = [torch.arange(len(pfx), device=dev) for pfx, _ in groups]
            suf_pos = [[torch.arange(len(pfx), len(pfx) + len(x), device=dev) for x in sfx] for pfx, sfx in groups]
            for i in range(self.n_layers):
                layer = self._layers[i] if self.resident else self._load_layer(i)
                last = i == self.n_layers - 1
                for g in range(len(groups)):
                    past = None
                    if pre[g] is not None:
                        pre[g], past = self._layer(pre[g], layer, pre_pos[g], last_only=False, keep_kv=True, kv_only=last)
                    suf[g] = [self._layer(h, layer, p, last_only=last, past=past) for h, p in zip(suf[g], suf_pos[g])]
                    del past
                if not self.resident:
                    del layer
                if dev == "mps":
                    torch.mps.synchronize()
            out = self._output if self.resident else self._get("output.weight")
            h = self._rms_norm(torch.cat([x for group in suf for x in group], dim=0), self.norm)
            logits = (h @ out.T).float()
            if not self.resident:
                del out
            result = torch.log_softmax(logits, dim=-1).cpu()
            if dev == "mps":
                torch.mps.empty_cache()
            return result


# -- scoring ---------------------------------------------------------------------------------


class BespokeScorer:
    """Scores (claim, text) pairs with Bespoke-MiniCheck-7B, as the original LLMCheck.score does."""

    def __init__(self, path: str, device: str, resident: bool | None = None) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        # tokenizer.json carries a truncation length of 869 tokens; the Hugging Face tokenizer used
        # by the original ignores it, so must we, or long texts lose their end (and the claim).
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.net = InternLM2(path, device, resident=resident)
        # Tokens that decode to "yes" in any capitalisation, without a leading space (as vLLM decodes them).
        vocab = self.tokenizer.get_vocab()
        self.yes_ids = {i for tok, i in vocab.items() if tok.replace("▁", " ").lower() == "yes"}

    def _n_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def split_text(self, text: str) -> List[str]:
        from .core import sent_tokenize_with_newlines

        sentences = sent_tokenize_with_newlines(text) or [""]
        chunks = [c.replace(" \n ", "\n").strip() for c in self._group(sentences)]
        return [c for c in chunks if c != ""]

    def _group(self, sentences: List[str]) -> Iterator[str]:
        current: List[str] = []
        count = 0
        for sentence in sentences:
            n = self._n_tokens(sentence)
            if count + n > CHUNK_SIZE:
                yield " ".join(current)
                current = [sentence]
                count = n
            else:
                current.append(sentence)
                count += n
        if current:
            yield " ".join(current)

    @staticmethod
    def claim_sentences(claim: str) -> List[str]:
        from nltk.tokenize import sent_tokenize

        return sent_tokenize(claim) or [claim]

    def _support_prob(self, logprobs) -> float:
        top = self.net.torch.topk(logprobs, TOP_LOGPROBS)
        return float(sum(math.exp(lp) for lp, i in zip(top.values.tolist(), top.indices.tolist()) if i in self.yes_ids))

    def score(self, claims: Sequence[str], texts: Sequence[str]) -> List[float]:
        jobs = []  # ((pair index, chunk index, sentence index), document chunk, token ids)
        shapes = {}
        for p, (claim, text) in enumerate(zip(claims, texts)):
            if not text.strip():
                continue
            chunks = self.split_text(text) or [""]
            sentences = self.claim_sentences(claim)
            shapes[p] = (len(chunks), len(sentences))
            for c, chunk in enumerate(chunks):
                for s, sentence in enumerate(sentences):
                    # The prompt starts with "<s>" and the tokenizer adds another, as in vLLM.
                    ids = self.tokenizer.encode(build_prompt(chunk, sentence), add_special_tokens=DOUBLE_BOS).ids
                    jobs.append(((p, c, s), chunk, ids))
        probs = {}
        for batch in _batches(_share_prefixes(jobs)):
            logprobs = self.net.next_token_logprobs([(pfx, [x[1] for x in items]) for pfx, items in batch])
            keys = [key for _, items in batch for key, _ in items]
            for key, row in zip(keys, logprobs):
                probs[key] = self._support_prob(row)
        out = []
        for p in range(len(claims)):
            if p not in shapes:
                out.append(0.0)
                continue
            n_chunks, n_sent = shapes[p]
            out.append(min(max(probs[(p, c, s)] for c in range(n_chunks)) for s in range(n_sent)))
        return out


def _share_prefixes(jobs: list) -> list:
    """Group the prompts for the same document chunk (one per claim sentence); they share all
    tokens up to the claim. Returns [(prefix ids, [(key, suffix ids), ...]), ...]; every suffix
    keeps at least one token."""
    by_doc: Dict[str, list] = {}
    for key, chunk, ids in jobs:
        by_doc.setdefault(chunk, []).append((key, ids))
    groups = []
    for items in by_doc.values():
        n = min(len(ids) for _, ids in items) - 1
        first = items[0][1]
        for _, ids in items[1:]:
            m = 0
            while m < n and ids[m] == first[m]:
                m += 1
            n = m
        if len(items) == 1:
            n = 0  # nothing to share
        groups.append((list(first[:n]), [(key, ids[n:]) for key, ids in items]))
    return groups


def _batches(groups: list) -> Iterator[list]:
    batch, tokens = [], 0
    for group in sorted(groups, key=lambda g: len(g[0]) + sum(len(x) for _, x in g[1])):
        n = len(group[0]) + sum(len(x) for _, x in group[1])
        if batch and tokens + n > TOKENS_PER_BATCH:
            yield batch
            batch, tokens = [], 0
        batch.append(group)
        tokens += n
    if batch:
        yield batch
