"""Install-time work: download models and sentence-splitter data, write paths into the clients.

Called by install.sh as `bin/minicheck setup ...`. This is the only part that uses the internet.
"""

from __future__ import annotations

import datetime as _dt
import gc
import json
import os
import re
import shutil
import sys
from fnmatch import fnmatch

from .core import INSTALLED_MARKER, MODELS, MiniCheckError, T5_LABEL_TOKENS, check_model_name, model_dir

# Files fetched from Hugging Face: weights, config and everything the tokenizers need.
DOWNLOAD_PATTERNS = ["*.json", "*.model", "merges.txt", "pytorch_model.bin"]
# Written fresh by save_pretrained(); all other downloaded files are copied as they are.
WRITTEN_BY_SAVE = {"config.json", "generation_config.json", "pytorch_model.bin"}

# Bespoke-MiniCheck-7B: the published safetensors are used as they are (no code files are fetched).
LLM_PATTERNS = [
    "*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "License.md", "README.md",
]
LLM_LAYERS_PER_SHARD = 8

PROBE_TEXT = "A group of students gather in the school library to study for their upcoming final exams."
PROBE_CLAIM = "The students are preparing for an examination."


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def install_nltk_data(root: str) -> None:
    import nltk

    target = os.path.join(root, "nltk_data")
    if os.path.isdir(os.path.join(target, "tokenizers", "punkt_tab", "english")):
        log("    sentence splitter data: already there")
        return
    log("    sentence splitter data (nltk punkt_tab) ...")
    if not nltk.download("punkt_tab", download_dir=target, quiet=True, raise_on_error=True):
        raise MiniCheckError("could not download the nltk sentence splitter data (punkt_tab)")


def _download(spec: dict, target: str, attempts: int = 5) -> None:
    """Fetch the model files at the pinned revision. Interrupted downloads resume on the next try."""
    import time

    from huggingface_hub import hf_hub_download, list_repo_files
    from huggingface_hub.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # no "unauthenticated requests" notice; no token is needed
    for attempt in range(1, attempts + 1):
        try:
            files = list_repo_files(spec["repo"], revision=spec["revision"])
            wanted = [f for f in files if "/" not in f and any(fnmatch(f, p) for p in DOWNLOAD_PATTERNS)]
            # Small files first; the weights last, with a progress bar in bytes.
            for fname in sorted(wanted, key=lambda f: f == "pytorch_model.bin"):
                hf_hub_download(spec["repo"], fname, revision=spec["revision"], local_dir=target)
            return
        except Exception as e:  # network trouble: wait and try again
            if attempt == attempts:
                raise MiniCheckError(
                    f"download of {spec['repo']} failed ({type(e).__name__}: {e}). "
                    "Check the internet connection and run install.sh again; it continues where it stopped."
                ) from None
            wait = 10 * attempt
            log(f"    download problem ({type(e).__name__}); trying again in {wait} s ...")
            time.sleep(wait)


def _load(path: str, kind: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if kind == "seq2seq":
        net = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float32)
    else:
        net = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, dtype=torch.float32)
    return tok, net.eval()


def _probe(tok, net, kind: str):
    """Raw model output for one fixed input, used to prove the conversion changed nothing."""
    import torch

    text = tok.eos_token.join([PROBE_TEXT, PROBE_CLAIM])
    with torch.inference_mode():
        if kind == "seq2seq":
            enc = tok(["predict: " + text], return_tensors="pt")
            dec = torch.zeros((1, 1), dtype=torch.long)
            logits = net(**enc, decoder_input_ids=dec).logits.squeeze(1)
            return logits[:, T5_LABEL_TOKENS].clone()
        enc = tok([text], return_tensors="pt")
        return net(**enc).logits.clone()


def _download_llm(spec: dict, target: str, attempts: int = 5) -> None:
    import time

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    for attempt in range(1, attempts + 1):
        try:
            snapshot_download(spec["repo"], revision=spec["revision"], local_dir=target, allow_patterns=LLM_PATTERNS)
            return
        except Exception as e:
            if attempt == attempts:
                raise MiniCheckError(
                    f"download of {spec['repo']} failed ({type(e).__name__}: {e}). "
                    "Check the internet connection and run install.sh again; it continues where it stopped."
                ) from None
            wait = 10 * attempt
            log(f"    download problem ({type(e).__name__}); trying again in {wait} s ...")
            time.sleep(wait)


def _write_marker(folder: str, name: str, spec: dict, fmt: str) -> None:
    marker = {
        "model": name,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "format": fmt,
        "installed": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    if spec.get("license"):
        marker["license"] = spec["license"]
    with open(os.path.join(folder, INSTALLED_MARKER), "w", encoding="utf-8") as f:
        json.dump(marker, f, indent=2)
    for fname in os.listdir(folder):
        if os.path.isfile(os.path.join(folder, fname)):
            os.chmod(os.path.join(folder, fname), 0o644)


def _quantize_llm(source: str, staging: str) -> None:
    """8-bit copy of the 7B weights, written shard by shard so it fits in 16 GB of memory."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from .bespoke import quantize_8bit

    with open(os.path.join(source, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    with open(os.path.join(source, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    n_layers = config["num_hidden_layers"]

    def shard_of(name: str) -> int:
        m = re.match(r"model\.layers\.(\d+)\.", name)
        return 1 + int(m.group(1)) // LLM_LAYERS_PER_SHARD if m else 0

    n_shards = 1 + (n_layers + LLM_LAYERS_PER_SHARD - 1) // LLM_LAYERS_PER_SHARD
    handles = {}
    new_map = {}
    os.makedirs(staging, exist_ok=True)
    for shard in range(n_shards):
        tensors = {}
        for name in sorted(n for n in weight_map if shard_of(n) == shard):
            fn = os.path.join(source, weight_map[name])
            if fn not in handles:
                handles[fn] = safe_open(fn, framework="pt", device="cpu")
            w = handles[fn].get_tensor(name)
            if w.dim() == 2:
                q, scale = quantize_8bit(w)
                tensors[name + ".q8"], tensors[name + ".scale"] = q.contiguous(), scale.contiguous()
            else:
                tensors[name] = w.to(torch.bfloat16).contiguous()
        fname = f"model-8bit-{shard + 1:05d}-of-{n_shards:05d}.safetensors"
        save_file(tensors, os.path.join(staging, fname), metadata={"format": "pt"})
        new_map.update({k: fname for k in tensors})
        log(f"    8-bit weights: part {shard + 1} of {n_shards} written")
        del tensors
        gc.collect()
    with open(os.path.join(staging, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": new_map}, f, indent=2)
    config["minicheck_local_8bit"] = True
    with open(os.path.join(staging, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    for fname in os.listdir(source):
        if fname.endswith((".json", ".md")) and fname not in ("config.json", "model.safetensors.index.json", INSTALLED_MARKER):
            shutil.copy2(os.path.join(source, fname), os.path.join(staging, fname))


def install_llm(root: str, name: str, keep_download: bool) -> None:
    """bespoke-7b: the published weights as they are. bespoke-7b-8bit: an 8-bit copy made from them."""
    spec = check_model_name(name)
    models_dir = os.path.join(root, "models")
    final = model_dir(models_dir, name)
    full = model_dir(models_dir, "bespoke-7b")
    download = os.path.join(models_dir, ".download-bespoke-7b")
    os.makedirs(models_dir, exist_ok=True)

    if spec["bits"] == 16:
        log(f"    model {name}: downloading {spec['repo']} (about {spec['download_gb']} GB; license {spec['license']}) ...")
        _download_llm(spec, download)
        shutil.rmtree(os.path.join(download, ".cache"), ignore_errors=True)
        _write_marker(download, name, spec, "safetensors as published (bf16)")
        shutil.rmtree(final, ignore_errors=True)
        os.replace(download, final)
        log(f"    model {name}: ready")
        return

    if os.path.isfile(os.path.join(full, INSTALLED_MARKER)):
        source = full
    else:
        log(f"    model {name}: downloading {spec['repo']} (about {spec['download_gb']} GB; license {spec['license']}) ...")
        _download_llm(spec, download)
        source = download
    staging = os.path.join(models_dir, f".staging-{name}")
    shutil.rmtree(staging, ignore_errors=True)
    log(f"    model {name}: making the 8-bit copy (about {spec['disk_gb']} GB) ...")
    _quantize_llm(source, staging)
    _write_marker(staging, name, spec, "8-bit weights (symmetric, one scale per 64) made from the published bf16 safetensors")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(staging, final)
    if source == download and not keep_download:
        shutil.rmtree(download, ignore_errors=True)
    log(f"    model {name}: ready")


def install_model(root: str, name: str, keep_download: bool = False) -> None:
    spec = check_model_name(name)
    models_dir = os.path.join(root, "models")
    final = os.path.join(models_dir, name)
    if os.path.isfile(os.path.join(final, INSTALLED_MARKER)):
        log(f"    model {name}: already installed")
        return
    if spec["kind"] == "llm":
        install_llm(root, name, keep_download)
        return

    download = os.path.join(models_dir, f".download-{name}")
    staging = os.path.join(models_dir, f".staging-{name}")
    os.makedirs(models_dir, exist_ok=True)
    shutil.rmtree(staging, ignore_errors=True)

    log(f"    model {name}: downloading {spec['repo']} (about {spec['download_gb']} GB) ...")
    _download(spec, download)

    log(f"    model {name}: converting to safetensors (loads faster, no pickle) ...")
    tok, net = _load(download, spec["kind"])
    before = _probe(tok, net, spec["kind"])
    net.save_pretrained(staging, safe_serialization=True)
    del net, tok
    gc.collect()
    for fname in os.listdir(download):
        src = os.path.join(download, fname)
        if fname not in WRITTEN_BY_SAVE and os.path.isfile(src):
            shutil.copy2(src, os.path.join(staging, fname))

    log(f"    model {name}: checking the converted copy gives identical output ...")
    tok, net = _load(staging, spec["kind"])
    after = _probe(tok, net, spec["kind"])
    del net, tok
    gc.collect()
    if before.shape != after.shape or not bool((before == after).all()):
        raise MiniCheckError(
            f"converted model {name} does not match the original "
            f"(max difference {float((before - after).abs().max())}); nothing was installed"
        )

    marker = {
        "model": name,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "format": "safetensors (converted from pytorch_model.bin, output verified identical)",
        "installed": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(staging, INSTALLED_MARKER), "w", encoding="utf-8") as f:
        json.dump(marker, f, indent=2)
    for fname in os.listdir(staging):
        os.chmod(os.path.join(staging, fname), 0o644)  # safetensors writes the weights as 0600
    shutil.rmtree(final, ignore_errors=True)
    os.replace(staging, final)
    shutil.rmtree(download, ignore_errors=True)
    log(f"    model {name}: ready")


def write_home_into_clients(root: str) -> None:
    """Store this folder's path in the Python and R clients, so they find the tool by themselves."""
    literal = json.dumps(root)  # a valid string literal in both Python and R
    targets = [
        (os.path.join(root, "python", "minicheck_local.py"), r"^MINICHECK_HOME_DEFAULT = .*$", f"MINICHECK_HOME_DEFAULT = {literal}"),
        (os.path.join(root, "r", "minicheck_local.R"), r"^\.minicheck_home_default <- .*$", f".minicheck_home_default <- {literal}"),
    ]
    for path, pattern, line in targets:
        with open(path, encoding="utf-8") as f:
            src = f.read()
        new, n = re.subn(pattern, lambda _m: line, src, count=1, flags=re.M)
        if n != 1:
            raise MiniCheckError(f"could not find the install-path line in {path}")
        if new != src:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new)


def run_setup(root: str, models: list) -> None:
    for name in models:
        check_model_name(name)
    install_nltk_data(root)
    # The full 7B model first: the 8-bit copy is then made from it instead of downloading again.
    models = sorted(models, key=lambda m: (MODELS[m]["kind"] == "llm", MODELS[m].get("bits", 0) != 16))
    for name in models:
        install_model(root, name)
    write_home_into_clients(root)
