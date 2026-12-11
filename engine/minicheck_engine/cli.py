"""Command line for MiniCheck Local. Run it through bin/minicheck, not directly."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time

from . import __version__
from .core import DEFAULT_MODEL, DEVICES, default_model, MODELS, SMALL_MODELS, MiniCheckError, Scorer, installed_models, read_marker

# The example from the MiniCheck README, with the numbers published there (flan-t5-large on CPU,
# Bespoke-MiniCheck-7B with vLLM on an NVIDIA GPU), and how close a result has to be.
REFERENCE_TEXT = "A group of students gather in the school library to study for their upcoming final exams."
REFERENCE_CLAIMS = ["The students are preparing for an examination.", "The students are on vacation."]
REFERENCE_PROBS = {
    "flan-t5-large": ([0.9805923700332642, 0.007121330592781305], 1e-3),
    "bespoke-7b": ([0.9840446675150499, 0.010986349594852094], 1e-2),
    "bespoke-7b-8bit": ([0.9840446675150499, 0.010986349594852094], 2e-2),
}
LLM_PAIRS_PER_STEP = 32  # pairs given to the 7B model at once when scoring a CSV

DELIMITERS = [",", ";", "\t"]


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# -- argument parsing ------------------------------------------------------------


def _model_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model",
        default=None,
        choices=list(MODELS),
        help=f"default: {DEFAULT_MODEL} if it is installed, otherwise the installed model",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=list(DEVICES),
        help="auto (default: cpu for the small models, which matches the official code exactly; mps for the 7B models), "
        "cpu, or mps (the Mac GPU: 2-3x faster for the small models, differs by ~1e-6)",
    )
    p.add_argument("--batch-size", type=int, default=16, help="chunks per model call for long texts (default 16)")
    p.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="cut long texts into chunks of this many words (flan-t5) or tokens (others); default as in MiniCheck",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minicheck",
        description="MiniCheck, offline on this Mac: the probability that a text supports a claim.",
    )
    parser.add_argument("--version", action="version", version=f"MiniCheck Local {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")
    sub.required = True

    p = sub.add_parser(
        "score",
        help="score one pair, or every row of a CSV file",
        description=(
            "One pair:  minicheck score --claim 'The sky is blue.' --text 'The sky was blue all day.'\n"
            "CSV file:  minicheck score --input pairs.csv --output scored.csv\n"
            "The CSV needs a column 'claim' and a column 'text' (comma, semicolon or tab separated, UTF-8)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--claim", help="the claim to check")
    p.add_argument("--text", help="the text the claim should be supported by")
    p.add_argument("--input", "-i", metavar="FILE", help="CSV file with one pair per row ('-' reads stdin)")
    p.add_argument("--output", "-o", metavar="FILE", help="where to write the result (default: the screen)")
    p.add_argument("--claim-column", default="claim", help="name of the claim column (default: claim)")
    p.add_argument("--text-column", default="text", help="name of the text column (default: text)")
    p.add_argument(
        "--probabilities-only",
        action="store_true",
        help="write one probability per line instead of the CSV with a probability column",
    )
    _model_options(p)

    p = sub.add_parser(
        "serve",
        help="keep the model loaded and answer JSON lines on stdin (used by the Python client)",
    )
    _model_options(p)

    p = sub.add_parser("selftest", help="score the MiniCheck README example and compare with the published numbers")
    p.add_argument("--model", choices=list(MODELS), help="default: every installed model")
    p.add_argument("--device", default="auto", choices=list(DEVICES))

    sub.add_parser("info", help="show versions and installed models")

    p = sub.add_parser("setup", help="used by install.sh: download models and data")
    p.add_argument("--models", default=DEFAULT_MODEL, help="comma-separated model names, or 'all'")
    return parser


# -- commands ----------------------------------------------------------------------


def make_scorer(args, models_dir: str) -> Scorer:
    return Scorer(
        model=args.model,
        device=args.device,
        models_dir=models_dir,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
    )


def _detect_delimiter(header: str, needed: list) -> str:
    for d in DELIMITERS:
        fields = next(csv.reader([header], delimiter=d), [])
        if all(col in fields for col in needed):
            return d
    found = next(csv.reader([header]), [])
    raise MiniCheckError(
        f"the CSV needs the columns {' and '.join(repr(c) for c in needed)}; its first line is: {header.strip()[:200]!r}"
        + ("" if len(found) > 1 else " (use comma, semicolon or tab between columns)")
    )


def read_pairs(path: str, claim_col: str, text_col: str):
    csv.field_size_limit(2**31 - 1)
    try:
        if path == "-":
            sys.stdin.reconfigure(encoding="utf-8-sig", newline="")
            data = sys.stdin.read()
        else:
            with open(path, encoding="utf-8-sig", newline="") as f:
                data = f.read()
    except FileNotFoundError:
        raise MiniCheckError(f"input file not found: {path}") from None
    except UnicodeDecodeError:
        raise MiniCheckError(
            f"{path} is not UTF-8 text. In Excel use 'Save as > CSV UTF-8'; in R use fileEncoding = 'UTF-8'."
        ) from None
    if not data.strip():
        raise MiniCheckError(f"{path} is empty")
    header = io.StringIO(data, newline="").readline()
    delimiter = _detect_delimiter(header, [claim_col, text_col])
    reader = csv.DictReader(io.StringIO(data, newline=""), delimiter=delimiter)
    rows = list(reader)
    for line_no, row in enumerate(rows, start=2):
        if row.get(claim_col) is None or row.get(text_col) is None:
            raise MiniCheckError(f"row {line_no - 1} of {path} has too few columns")
    return rows, list(reader.fieldnames), delimiter


def score_all(scorer: Scorer, claims: list, texts: list) -> list:
    n = len(claims)
    out = []
    start = last = time.time()
    step = LLM_PAIRS_PER_STEP if scorer.kind == "llm" else 1
    for j in range(0, n, step):
        out.extend(scorer.score(claims[j : j + step], texts[j : j + step]))
        i = len(out)
        now = time.time()
        if n >= 20 and (now - last >= 5 or i == n):
            log(f"minicheck: {i}/{n} scored ({now - start:.0f} s)")
            last = now
    return out


def _open_output(path):
    if path in (None, "-"):
        sys.stdout.reconfigure(encoding="utf-8")
        return sys.stdout, False
    return open(path, "w", encoding="utf-8", newline=""), True


def cmd_score(args, models_dir: str) -> int:
    single = args.claim is not None or args.text is not None
    if single and args.input:
        raise MiniCheckError("use either --claim and --text, or --input, not both")
    if single:
        if args.claim is None or args.text is None:
            raise MiniCheckError("--claim and --text go together")
        prob = make_scorer(args, models_dir).score_one(args.claim, args.text)
        out, close = _open_output(args.output)
        out.write(f"{prob!r}\n")
        if close:
            out.close()
        return 0
    if not args.input:
        raise MiniCheckError("give --claim and --text, or --input FILE.csv (see: minicheck score --help)")

    rows, fieldnames, delimiter = read_pairs(args.input, args.claim_column, args.text_column)
    claims = [r[args.claim_column] for r in rows]
    texts = [r[args.text_column] for r in rows]
    if len(rows) >= 20:
        log(f"minicheck: {len(rows)} pairs, model {args.model or default_model(models_dir)} on {args.device}")
    probs = score_all(make_scorer(args, models_dir), claims, texts) if rows else []

    out, close = _open_output(args.output)
    try:
        if args.probabilities_only:
            out.writelines(f"{p!r}\n" for p in probs)
        else:
            columns = fieldnames + ([] if "probability" in fieldnames else ["probability"])
            writer = csv.DictWriter(out, fieldnames=columns, delimiter=delimiter, extrasaction="ignore")
            writer.writeheader()
            for row, p in zip(rows, probs):
                row["probability"] = repr(p)
                writer.writerow(row)
    finally:
        if close:
            out.close()
    return 0


def cmd_serve(args, models_dir: str) -> int:
    """JSON lines protocol. Each request {"claims": [...], "texts": [...]} gets one answer line:
    {"ok": true, "probabilities": [...]} or {"ok": false, "error": "..."}.
    The first line sent is {"ok": true, "ready": true, ...} once the model is loaded."""
    proto = sys.stdout
    proto.reconfigure(encoding="utf-8")
    sys.stdout = sys.stderr  # stray prints from libraries must not mix into the protocol
    sys.stdin.reconfigure(encoding="utf-8")

    def send(obj) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    try:
        scorer = make_scorer(args, models_dir)
    except MiniCheckError as e:
        send({"ok": False, "error": str(e)})
        return 2
    send({"ok": True, "ready": True, "model": scorer.name, "device": scorer.device, "version": __version__})

    while True:
        line = sys.stdin.readline()
        if not line:
            return 0
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            claims, texts = req.get("claims"), req.get("texts")
            if not isinstance(claims, list) or not isinstance(texts, list):
                raise MiniCheckError("a request needs the lists 'claims' and 'texts'")
            send({"ok": True, "probabilities": scorer.score(claims, texts)})
        except MiniCheckError as e:
            send({"ok": False, "error": str(e)})
        except json.JSONDecodeError as e:
            send({"ok": False, "error": f"request is not valid JSON: {e}"})
        except Exception as e:  # keep serving; report the problem to the caller
            send({"ok": False, "error": f"{type(e).__name__}: {e}"})


def cmd_selftest(args, models_dir: str) -> int:
    names = [args.model] if args.model else installed_models(models_dir)
    if not names:
        raise MiniCheckError("no model is installed yet; run: bash install.sh")
    all_ok = True
    for name in names:
        scorer = Scorer(model=name, device=args.device, models_dir=models_dir)
        p = scorer.score(REFERENCE_CLAIMS, [REFERENCE_TEXT] * len(REFERENCE_CLAIMS))
        ref, tolerance = REFERENCE_PROBS.get(name, (None, None))
        if ref:
            ok = all(abs(a - b) < tolerance for a, b in zip(p, ref))
            expected = f"published: {ref[0]:.4f} / {ref[1]:.4f}"
        else:
            ok = p[0] > 0.5 > p[1]
            expected = "expected: first > 0.5 > second"
        print(f"{name} on {scorer.device}: {p[0]:.4f} / {p[1]:.4f}   ({expected})   {'OK' if ok else 'FAILED'}")
        all_ok = all_ok and ok
    return 0 if all_ok else 1


def cmd_info(root: str, models_dir: str) -> int:
    import platform

    import torch
    import transformers

    print(f"MiniCheck Local {__version__}")
    print(f"folder:        {root}")
    print(f"python:        {platform.python_version()}")
    print(f"torch:         {torch.__version__} (Mac GPU 'mps' available: {torch.backends.mps.is_available()})")
    print(f"transformers:  {transformers.__version__}")
    names = installed_models(models_dir)
    print("models:        " + (", ".join(names) if names else "none yet (run: bash install.sh)"))
    for name in names:
        m = read_marker(models_dir, name)
        lic = f", license {m['license']}" if m.get("license") else ""
        print(f"  {name}: {m['repo']} @ {m['revision'][:10]}, installed {m['installed']}{lic}")
    return 0


def main(argv: list, root: str) -> int:
    args = build_parser().parse_args(argv)
    models_dir = os.path.join(root, "models")

    import nltk

    nltk.data.path[:] = [os.path.join(root, "nltk_data")]  # only this folder's copy

    try:
        if args.command == "setup":
            from .setup_models import run_setup

            names = list(SMALL_MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
            run_setup(root, names)
            return 0
        if args.command == "score":
            return cmd_score(args, models_dir)
        if args.command == "serve":
            return cmd_serve(args, models_dir)
        if args.command == "selftest":
            return cmd_selftest(args, models_dir)
        if args.command == "info":
            return cmd_info(root, models_dir)
    except MiniCheckError as e:
        log(f"minicheck: {e}")
        return 2
    except KeyboardInterrupt:
        return 130
    return 1
