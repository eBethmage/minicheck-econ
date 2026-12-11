"""MiniCheck Local from Python: the probability that a text supports a claim.

Works with any Python 3.8+ and needs only the standard library: the model runs in
MiniCheck Local's own private Python, which this module starts in the background.

    import sys; sys.path.insert(0, "/path/to/minicheck-econ/python")
    import minicheck_local as mc

    mc.score("The students are preparing for an exam.",
             "A group of students study in the library for their final exams.")
    # -> 0.98...

    mc.score(claim, text)                  # one claim, one text         -> p
    mc.score([c1, c2], text)               # many claims, one text       -> [p1, p2]
    mc.score(claim, [t1, t2])              # one claim, many texts       -> [p1, p2]
    mc.score([c1, c2], [t1, t2])           # pairs: c1 with t1, c2 with t2 -> [p1, p2]
    mc.score_matrix([c1, c2], [t1, t2, t3])  # every claim with every text -> 2 x 3 list of lists
    mc.score_csv("pairs.csv")              # every row of a CSV with columns claim, text -> rows

The first call loads the model (a few seconds); later calls in the same Python
session reuse it. Without model=..., it uses flan-t5-large if that is installed,
otherwise the model that is. For another model or the Mac GPU:

    mc.score(claims, texts, model="deberta-v3-large", device="mps")
    mc.score(claims, texts, model="bespoke-7b")       # Bespoke-MiniCheck-7B (install it first)

The 7B models are much faster when you pass many pairs in one call.

or keep an explicit handle:

    with mc.MiniCheck(model="flan-t5-large") as checker:
        checker.score(claims, texts)
"""

import atexit
import csv
import io
import json
import os
import subprocess
import threading

__all__ = ["score", "score_matrix", "score_csv", "find_home", "MiniCheck", "MiniCheckError", "close_all"]

# Set by install.sh to the folder MiniCheck Local was installed in.
MINICHECK_HOME_DEFAULT = None

# None: flan-t5-large if it is installed, otherwise the model that is installed.
DEFAULT_MODEL = None


class MiniCheckError(RuntimeError):
    """MiniCheck Local could not be started or could not score the input."""


def find_home(home=None):
    """The MiniCheck Local folder: the home argument, else $MINICHECK_HOME, else the installation
    this file sits in, else the install path recorded by install.sh (for a copied client file)."""
    if home:
        if not _is_home(home):
            raise MiniCheckError("no MiniCheck Local installation at home=%r (expected bin/minicheck there)" % home)
        return os.path.abspath(home)
    env = os.environ.get("MINICHECK_HOME")
    if env:
        if not _is_home(env):
            raise MiniCheckError("MINICHECK_HOME=%r does not contain bin/minicheck" % env)
        return os.path.abspath(env)
    for candidate in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))), MINICHECK_HOME_DEFAULT):
        if candidate and _is_home(candidate):
            return candidate
    raise MiniCheckError(
        "cannot find MiniCheck Local. Pass home='/path/to/minicheck-econ' or set the "
        "environment variable MINICHECK_HOME."
    )


def _is_home(path):
    return os.path.isfile(os.path.join(path, "bin", "minicheck"))


def _read_csv(path, claim_column, text_column):
    csv.field_size_limit(2**31 - 1)
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            data = f.read()
    except UnicodeDecodeError:
        raise MiniCheckError("%s is not UTF-8 text (in Excel: Save as > CSV UTF-8)" % path) from None
    header = io.StringIO(data, newline="").readline()
    for delimiter in (",", ";", "\t"):
        fields = next(csv.reader([header], delimiter=delimiter), [])
        if claim_column in fields and text_column in fields:
            break
    else:
        raise MiniCheckError(
            "%s needs the columns %r and %r; its first line is %r" % (path, claim_column, text_column, header.strip()[:200])
        )
    reader = csv.DictReader(io.StringIO(data, newline=""), delimiter=delimiter)
    rows = list(reader)
    for i, row in enumerate(rows, start=1):
        if row.get(claim_column) is None or row.get(text_column) is None:
            raise MiniCheckError("row %d of %s has too few columns" % (i, path))
    return rows, list(reader.fieldnames), delimiter


def _as_list(value, name):
    if isinstance(value, str):
        return [value], True
    try:
        items = list(value)
    except TypeError:
        raise TypeError("%s must be a string or a list of strings" % name) from None
    for i, item in enumerate(items):
        if not isinstance(item, str):
            raise TypeError("%s[%d] is %s, not a string" % (name, i, type(item).__name__))
    return items, False


class MiniCheck:
    """One loaded model in a background process. Use close() or a with-block to stop it."""

    def __init__(self, model=DEFAULT_MODEL, device="auto", home=None):
        self.model = model
        self.device = device
        self.home = find_home(home)
        self._proc = None
        self._lock = threading.Lock()

    def _start(self):
        cmd = [os.path.join(self.home, "bin", "minicheck"), "serve", "--device", self.device]
        if self.model:
            cmd += ["--model", self.model]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,  # messages from the engine go to this process's stderr
                encoding="utf-8",
                bufsize=1,
            )
        except OSError as e:
            raise MiniCheckError("could not start %s: %s" % (cmd[0], e)) from None
        hello = self._read()
        if not hello.get("ok"):
            self.close()
            raise MiniCheckError(hello.get("error", "the engine did not start"))

    def _read(self):
        line = self._proc.stdout.readline()
        if not line:
            code = self._proc.wait()
            self._proc = None
            raise MiniCheckError(
                "the MiniCheck engine stopped (exit code %s); its messages are above. "
                "If it says 'not installed', run install.sh." % code
            )
        return json.loads(line)

    def score(self, claim, text):
        """Probability (0..1) that `text` supports `claim`.

        claim and text can each be a string or a list of strings. Two strings give one
        float; otherwise you get a list, and a single string is reused for every item
        of the other list."""
        claims, claim_single = _as_list(claim, "claim")
        texts, text_single = _as_list(text, "text")
        if claim_single and text_single:
            scalar = True
        else:
            scalar = False
            n = max(len(claims), len(texts))
            if claim_single:
                claims = claims * n
            if text_single:
                texts = texts * n
            if len(claims) != len(texts):
                raise ValueError("got %d claims but %d texts" % (len(claims), len(texts)))
            if n == 0:
                return []
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()
            try:
                self._proc.stdin.write(json.dumps({"claims": claims, "texts": texts}) + "\n")
                self._proc.stdin.flush()
            except BrokenPipeError:
                self._proc = None
                raise MiniCheckError("the MiniCheck engine stopped unexpectedly; try again") from None
            reply = self._read()
        if not reply.get("ok"):
            raise MiniCheckError(reply.get("error", "unknown error"))
        probs = reply["probabilities"]
        return probs[0] if scalar else probs

    def score_matrix(self, claims, texts):
        """Every claim against every text: result[i][j] is the probability that texts[j]
        supports claims[i]. max(result[i]) says whether any of the texts supports claim i."""
        claims, _ = _as_list(claims, "claims")
        texts, _ = _as_list(texts, "texts")
        if not claims or not texts:
            return [[] for _ in claims]
        flat = self.score([c for c in claims for _ in texts], [t for _ in claims for t in texts])
        m = len(texts)
        return [flat[i * m : (i + 1) * m] for i in range(len(claims))]

    def score_csv(self, path, output=None, claim_column="claim", text_column="text"):
        """Score every row of a CSV file (UTF-8; comma, semicolon or tab separated).

        Returns the rows as dicts with an added float "probability". With output="file.csv"
        the rows are also written there, in the same format plus a "probability" column."""
        rows, columns, delimiter = _read_csv(path, claim_column, text_column)
        probs = self.score([r[claim_column] for r in rows], [r[text_column] for r in rows])
        for row, p in zip(rows, probs):
            row["probability"] = p
        if output is not None:
            if "probability" not in columns:
                columns = columns + ["probability"]
            with open(output, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns, delimiter=delimiter)
                writer.writeheader()
                writer.writerows(rows)
        return rows

    def close(self):
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.close()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


_shared = {}
_shared_lock = threading.Lock()


def _checker(model, device, home):
    key = (model, device, home)
    with _shared_lock:
        checker = _shared.get(key)
        if checker is None:
            checker = _shared[key] = MiniCheck(model=model, device=device, home=home)
    return checker


def score(claim, text, model=DEFAULT_MODEL, device="auto", home=None):
    """Probability (0..1) that `text` supports `claim`. See MiniCheck.score.

    Keeps the model loaded for the rest of the Python session."""
    return _checker(model, device, home).score(claim, text)


def score_matrix(claims, texts, model=DEFAULT_MODEL, device="auto", home=None):
    """Every claim against every text; result[i][j] is for claims[i] and texts[j].
    See MiniCheck.score_matrix."""
    return _checker(model, device, home).score_matrix(claims, texts)


def score_csv(path, output=None, claim_column="claim", text_column="text",
              model=DEFAULT_MODEL, device="auto", home=None):
    """Score every row of a CSV file with the columns claim and text. See MiniCheck.score_csv."""
    return _checker(model, device, home).score_csv(path, output, claim_column, text_column)


def close_all():
    """Stop all background processes started by score()."""
    with _shared_lock:
        for checker in _shared.values():
            checker.close()
        _shared.clear()


atexit.register(close_all)
