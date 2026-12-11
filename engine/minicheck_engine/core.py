"""MiniCheck scoring for the three small models: Flan-T5-Large, DeBERTa-v3-Large, RoBERTa-Large.
(Bespoke-MiniCheck-7B is in bespoke.py; Scorer hands it over.)

The scoring logic is adapted from the official implementation
https://github.com/Liyan06/MiniCheck (minicheck/inference.py, commit b58b9fa),
Copyright (c) Liyan Tang, Philippe Laban, Greg Durrett, Apache License 2.0
(see licenses/MiniCheck-code-Apache-2.0.txt).

Unchanged from the original: sentence splitting, chunking of long texts, the model
input format, the label tokens, and taking the maximum over chunks.
Changed: the model is loaded from this folder (no internet at run time), the device
is chosen explicitly (CPU by default, which matches the original exactly), an empty
text gives 0.0 instead of crashing, and there are no progress bars.
Verified: identical probabilities to the original code (difference 0.0) on test pairs
with short texts, multi-chunk texts, line breaks and over-long sentences.
"""

from __future__ import annotations

import json
import os
from typing import Iterator, List, Sequence

MODELS = {
    "flan-t5-large": {
        "repo": "lytang/MiniCheck-Flan-T5-Large",
        "revision": "96eafd01cee2d16cf81aaa2fb226b14f422a37b3",
        "kind": "seq2seq",
        "max_model_len": 2048,
        "chunk_size": 500,  # words
        "download_gb": 3.2,
    },
    "deberta-v3-large": {
        "repo": "lytang/MiniCheck-DeBERTa-v3-Large",
        "revision": "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb",
        "kind": "classifier",
        "max_model_len": 2048,
        "chunk_size": 400,  # tokens
        "download_gb": 1.8,
    },
    "roberta-large": {
        "repo": "lytang/MiniCheck-RoBERTa-Large",
        "revision": "74c8919647e61ed0f71bc177d94f10930f090068",
        "kind": "classifier",
        "max_model_len": 512,
        "chunk_size": 400,  # tokens
        "download_gb": 1.5,
    },
    "bespoke-7b": {
        "repo": "bespokelabs/Bespoke-MiniCheck-7B",
        "revision": "1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8",
        "kind": "llm",
        "bits": 16,
        "download_gb": 15.5,
        "disk_gb": 15.5,
        "license": "CC BY-NC 4.0",
    },
    "bespoke-7b-8bit": {
        "repo": "bespokelabs/Bespoke-MiniCheck-7B",
        "revision": "1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8",
        "kind": "llm",
        "bits": 8,
        "download_gb": 15.5,
        "disk_gb": 8.2,
        "license": "CC BY-NC 4.0",
    },
}
DEFAULT_MODEL = "flan-t5-large"
SMALL_MODELS = [m for m, spec in MODELS.items() if spec["kind"] != "llm"]  # what "--models all" installs
DEVICES = ("auto", "cpu", "mps")

# Flan-T5 answers with one token: id 3 means "not supported", id 209 means "supported".
T5_LABEL_TOKENS = [3, 209]

# Written into a model folder once it is fully installed and verified.
INSTALLED_MARKER = ".installed.json"


class MiniCheckError(Exception):
    """An error whose message is meant for the user."""


def model_dir(models_dir: str, name: str) -> str:
    return os.path.join(models_dir, name)


def installed_models(models_dir: str) -> List[str]:
    return [m for m in MODELS if os.path.isfile(os.path.join(models_dir, m, INSTALLED_MARKER))]


# Without a model name: flan-t5-large if it is installed, otherwise the first installed one of these.
DEFAULT_ORDER = ("flan-t5-large", "bespoke-7b", "bespoke-7b-8bit", "deberta-v3-large", "roberta-large")


def default_model(models_dir: str) -> str:
    have = set(installed_models(models_dir))
    return next((m for m in DEFAULT_ORDER if m in have), DEFAULT_MODEL)


def check_model_name(name: str) -> dict:
    if name not in MODELS:
        raise MiniCheckError(f"unknown model '{name}'. Choose one of: {', '.join(MODELS)}")
    return MODELS[name]


def resolve_device(device: str, model: str = DEFAULT_MODEL) -> str:
    """auto: the CPU for the small models (matches the official code exactly), the Mac GPU for the 7B ones."""
    import torch

    if device not in DEVICES:
        raise MiniCheckError(f"unknown device '{device}'. Choose one of: {', '.join(DEVICES)}")
    mps_ok = torch.backends.mps.is_available()
    if device == "auto":
        return "mps" if (mps_ok and MODELS[model]["kind"] == "llm") else "cpu"
    if device == "mps" and not mps_ok:
        raise MiniCheckError("device 'mps' (the Mac GPU) is not available here; use device 'cpu'")
    return device


def sent_tokenize_with_newlines(text: str) -> List[str]:
    """Split into sentences, keeping line breaks as separate items (as in the original)."""
    from nltk.tokenize import sent_tokenize

    tokenized_text: List[str] = []
    for block in text.split("\n"):
        tokenized_text.extend(sent_tokenize(block))
        tokenized_text.append("\n")
    return tokenized_text[:-1]


class Scorer:
    """Loads one MiniCheck model and scores (claim, text) pairs.

    score() returns, for each pair, the probability that the text supports the claim.
    """

    def __init__(
        self,
        model: str | None = None,
        device: str = "auto",
        models_dir: str = "models",
        batch_size: int = 16,
        chunk_size: int | None = None,
    ) -> None:
        if model is None:
            model = default_model(models_dir)
        spec = check_model_name(model)
        path = model_dir(models_dir, model)
        if not os.path.isfile(os.path.join(path, INSTALLED_MARKER)):
            raise MiniCheckError(
                f"model '{model}' is not installed. Install it with: bash install.sh --models {model}"
            )
        if batch_size < 1:
            raise MiniCheckError("batch size must be at least 1")
        if chunk_size is not None and chunk_size < 1:
            raise MiniCheckError("chunk size must be at least 1")

        import torch

        self._torch = torch
        self.name = model
        self.kind = spec["kind"]
        self.device = resolve_device(device, model)
        self.batch_size = batch_size
        if self.kind == "llm":
            from .bespoke import BespokeScorer

            self._llm = BespokeScorer(path, self.device)
            return

        from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

        self.chunk_size = chunk_size or spec["chunk_size"]
        self.max_model_len = spec["max_model_len"]

        self.tokenizer = AutoTokenizer.from_pretrained(path)
        if self.kind == "seq2seq":
            net = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float32)
        else:
            net = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, dtype=torch.float32)
        self.model = net.to(self.device).eval()

    # -- public -------------------------------------------------------------

    def score(self, claims: Sequence[str], texts: Sequence[str]) -> List[float]:
        if len(claims) != len(texts):
            raise MiniCheckError(f"got {len(claims)} claims but {len(texts)} texts")
        if self.kind == "llm":  # scored together: the 7B model is fastest with many pairs at once
            for c, t in zip(claims, texts):
                _check_strings(c, t)
            return self._llm.score(list(claims), list(texts))
        return [self.score_one(c, t) for c, t in zip(claims, texts)]

    def score_one(self, claim: str, text: str) -> float:
        _check_strings(claim, text)
        if self.kind == "llm":
            return self._llm.score([claim], [text])[0]
        if not text.strip():
            # Nothing can support the claim. (The original code crashes here, and the model
            # itself, given an empty document, answers about 0.65 for an unrelated claim.)
            return 0.0
        chunks = self.split_text(text)
        if not chunks:
            return 0.0
        pieces = [self.tokenizer.eos_token.join([chunk, claim]) for chunk in chunks]
        probs: List[float] = []
        with self._torch.inference_mode():
            for i in range(0, len(pieces), self.batch_size):
                probs.extend(self._support_probs(pieces[i : i + self.batch_size]))
        return max(probs)

    def split_text(self, text: str) -> List[str]:
        """The chunks a long text is cut into; each is checked against the claim."""
        if self.kind == "llm":
            return self._llm.split_text(text)
        sentences = sent_tokenize_with_newlines(text) or [""]
        chunks = [c.replace(" \n ", "\n").strip() for c in self._group(sentences)]
        return [c for c in chunks if c != ""]

    # -- internals (same logic as the original) --------------------------------

    def _group(self, sentences: List[str]) -> Iterator[str]:
        """Group sentences into chunks of about chunk_size words (Flan-T5) or tokens (others)."""
        current: List[str] = []
        count = 0
        for sentence in sentences:
            if self.kind == "seq2seq":
                n = len(sentence.split())
            else:
                n = len(
                    self.tokenizer(
                        sentence,
                        padding=False,
                        add_special_tokens=False,
                        max_length=self.max_model_len,
                        truncation=True,
                    )["input_ids"]
                )
            if count + n > self.chunk_size:
                yield " ".join(current)
                current = [sentence]
                count = n
            else:
                current.append(sentence)
                count += n
        if current:
            yield " ".join(current)

    def _support_probs(self, batch: List[str]) -> List[float]:
        torch = self._torch
        if self.kind == "seq2seq":
            enc = self.tokenizer(
                ["predict: " + t for t in batch],
                max_length=self.max_model_len,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            decoder_input_ids = torch.zeros((enc["input_ids"].size(0), 1), dtype=torch.long, device=self.device)
            logits = self.model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                decoder_input_ids=decoder_input_ids,
            ).logits.squeeze(1)
            probs = torch.softmax(logits[:, T5_LABEL_TOKENS].cpu(), dim=-1)
        else:
            enc = self.tokenizer(
                batch,
                max_length=self.max_model_len,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            probs = torch.softmax(self.model(**enc).logits, dim=1).cpu()
        return probs[:, 1].tolist()


def _check_strings(claim, text) -> None:
    if not isinstance(claim, str) or not isinstance(text, str):
        raise MiniCheckError("claim and text must be strings")


def read_marker(models_dir: str, name: str) -> dict:
    with open(os.path.join(models_dir, name, INSTALLED_MARKER), encoding="utf-8") as f:
        return json.load(f)
