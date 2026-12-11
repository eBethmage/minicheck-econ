"""Entry point for bin/minicheck: sets up an isolated, offline environment, then runs the CLI."""

import os
import site
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Only this folder's packages: the private Python was started with -I, so nothing
# from the user's own Python setup (PYTHONPATH, user site-packages) gets in.
site.addsitedir(os.path.join(ROOT, ".tools", "site-packages"))
sys.path.insert(0, os.path.join(ROOT, "engine"))

setup = sys.argv[1:2] == ["setup"]
offline = "0" if setup else "1"
os.environ.update(
    {
        "HF_HUB_OFFLINE": offline,
        "TRANSFORMERS_OFFLINE": offline,
        # Progress bars only while installing (downloads); never when scoring.
        "HF_HUB_DISABLE_PROGRESS_BARS": "0" if setup else "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": "60",
        "HF_HUB_ETAG_TIMEOUT": "30",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HOME": os.path.join(ROOT, ".tools", "hf-home"),
        "NLTK_DATA": os.path.join(ROOT, "nltk_data"),
        "TOKENIZERS_PARALLELISM": "false",
        "TRANSFORMERS_VERBOSITY": "error",
        "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
    }
)

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

from minicheck_engine.cli import main  # noqa: E402

sys.exit(main(sys.argv[1:], root=ROOT))
