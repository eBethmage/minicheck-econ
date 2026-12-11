# MiniCheck Local

You give it a claim and a text, and it returns the probability (0 to 1) that the text supports the claim.
It uses MiniCheck ([Tang, Laban & Durrett, EMNLP 2024](https://arxiv.org/abs/2404.10774)) and runs offline on your Mac, without an API.
You can call it from Python, from R or from the command line.

This tool accompanies our paper

> Eleftherios Bethmage and Johannes Zahner (2026). **Tracing the Spread of Inflation Narratives: The Transmission of FOMC Communication to Household Expectations via the Media.** No. 753, November 2026. [PDF](paper/Bethmage_Zahner_2026_Inflation_Narratives.pdf)

In the paper we use MiniCheck to detect inflation narratives: each narrative is phrased as a claim, and MiniCheck scores whether a paragraph of an FOMC press conference or a New York Times article supports it.
If you use this tool, please [cite the paper](#citation).

The paper's scores were computed with Bespoke-MiniCheck-7B through the Bespoke Labs API. With the model `bespoke-7b`, this tool runs the same model on your Mac and gives the same scores, up to the model's own rounding (see [Which model?](#which-model)).

## Install

You need a Mac with Apple Silicon (M1 or newer), about 7 GB of free disk space (more for the 7B models), and internet during the install.
You don't need Python, Homebrew or admin rights. Everything goes into this folder; to uninstall, delete the folder.

```bash
git clone https://github.com/eBethmage/minicheck-econ.git
cd minicheck-econ
bash install.sh
```

Without git, click **Code → Download ZIP** on GitHub, unpack it, and run `bash install.sh` inside the unpacked folder.

The installer first asks which model to install. It lists the pros and cons of each (summarized under [Which model?](#which-model)), along with your Mac's memory and free disk space. Press Enter for the default, `flan-t5-large`.

With `flan-t5-large` the install takes 10 to 30 minutes, mostly for the 3.2 GB model download; the 7B models take longer. If the connection drops, run it again and it continues where it stopped.
At the end it runs a self-test against the numbers published in the MiniCheck paper.

To add a model later, or to install without the question, name the model:

```bash
bash install.sh --models bespoke-7b         # the model behind the paper (15.5 GB download)
bash install.sh --models bespoke-7b-8bit    # the same with 8-bit weights (8.2 GB on disk; downloads 15.5 GB)
bash install.sh --models all                # the three small models
```

Without `model`, Python, R and the command line use `flan-t5-large` if it is installed, and otherwise the model you installed.

## Which model?

| model | on disk | speed | license | use it for |
|---|---|---|---|---|
| `flan-t5-large` (default) | 3.2 GB | 0.5 s for 400 words | MIT | everyday use on any Mac |
| `bespoke-7b` | 15.5 GB | 0.5 to 2 s per claim and paragraph on a 16 GB Mac | CC BY-NC 4.0, non-commercial only | reproducing the paper's scores |
| `bespoke-7b-8bit` | 8.2 GB | about a third slower than `bespoke-7b` | CC BY-NC 4.0, non-commercial only | the 7B model when disk space is tight |
| `deberta-v3-large`, `roberta-large` | 1.8 / 1.5 GB | faster than `flan-t5-large` | MIT | lots of text, when speed matters more than accuracy |

**`flan-t5-large`** is the default because it is small, installs in minutes and runs well on any Apple Silicon Mac. It is the most accurate of the three small MiniCheck models. On `cpu` it gives exactly the numbers of the official MiniCheck code. Long texts are cut into chunks of about 500 words, and the best-matching chunk decides.
Its scores are not the paper's. On 100 New York Times articles from the paper's data, it made the same supported / not supported call as the paper's scores for 87% of the article–narrative pairs. It flagged a narrative more often than the paper's model, sometimes in articles that don't contain it.

**`bespoke-7b`** is Bespoke-MiniCheck-7B (Bespoke Labs), the most accurate MiniCheck model and the one behind the paper's results. It reads up to about 32,000 tokens at once, so an article is scored as a whole. We checked it against the original scores:

- 136 scores from the Bespoke Labs API (FOMC paragraphs, New York Times paragraphs and whole articles): all within 0.031, and the same supported / not supported call in all 136.
- 8 New York Times articles from the paper's data, scored as a whole and paragraph by paragraph, against six narratives: about half of the scores are identical, and the rest differ by one rounding step (for example 0.5616 vs. 0.5919).

The remaining differences come from the model's 16-bit arithmetic: the scores come in small steps, and the Mac's GPU adds up the numbers in a different order than the GPUs behind the API, so a score sometimes lands one step away. The steps are 0.125 on the log-odds scale: around 0.03 near a probability of 0.5, and about 13% of the value for small probabilities.
The model needs 15.5 GB of disk. On a Mac with less than about 26 GB of memory, it is read from disk layer by layer: that works, but it is slow. The model's license allows only non-commercial use.

**`bespoke-7b-8bit`** stores the weights of Bespoke-MiniCheck-7B in 8 bits instead of 16, so it takes about half the disk space. The installer downloads the full model, converts it and deletes the download. It is not faster: on a 16 GB Mac it was about a third slower than `bespoke-7b`, because the weights are converted back for every step.
Its scores are close to the original, but not as close as those of `bespoke-7b`. Against the same 136 API scores, all were within 0.041, and the supported / not supported call was the same in 135 of 136; the exception was 0.5309 from the API and 0.4997 from the 8-bit model. To reproduce the paper, use `bespoke-7b`.

**`deberta-v3-large`** and **`roberta-large`** are the other two small MiniCheck models: faster and smaller than `flan-t5-large`, but less accurate.

## Try it

```bash
bin/python examples/example.py     # or: Rscript examples/example.R
```

This scores the 13 claims in `examples/pairs.csv` against a short text about the East River in New York. Some claims are correct, some are paraphrases, and some are subtly wrong (swapped digits, wrong place, negation, not in the text). The column `expected` gives the right answer for each.

In the examples below, `/path/to/minicheck-econ` stands for wherever this folder is on your Mac.
The end of `bash install.sh` prints the commands with the real path filled in.

## Python

The simplest way is to run your scripts with `bin/python`, the Python that comes with MiniCheck Local.
It already contains `minicheck_local`, pandas and numpy, so there is nothing else to set up.
Plain `python3 my_script.py` does not work: that Python doesn't know `minicheck_local`.

```bash
/path/to/minicheck-econ/bin/python my_script.py      # without a script: an interactive session
```

```python
import minicheck_local as mc

east   = "The East River connects Upper New York Bay with Long Island Sound and separates Manhattan from Brooklyn and Queens."
hudson = "The Hudson River rises in the Adirondack Mountains and flows into New York Harbor, between Manhattan and New Jersey."
claims = ["The East River separates Manhattan from Brooklyn.", "The Hudson River rises in the Adirondack Mountains."]

print(mc.score(claims[0], east))                 # one claim, one text   -> 0.930
print(mc.score(claims, east))                    # many claims, one text -> [0.930, 0.011]
print(mc.score(claims[0], [east, hudson]))       # one claim, many texts -> [0.930, 0.043]
print(mc.score(claims, [east, hudson]))          # pairs: 1st with 1st, 2nd with 2nd -> [0.930, 0.934]
print(mc.score_matrix(claims, [east, hudson]))   # every claim with every text -> [[0.930, 0.043], [0.011, 0.934]]

# a whole table with pandas
import pandas as pd
df = pd.read_csv(mc.find_home() + "/examples/pairs.csv")
df["probability"] = mc.score(df["claim"].tolist(), df["text"].tolist())
print(df[["probability", "claim"]])
```

In `score_matrix` the rows are the claims and the columns are the texts. The maximum of a row tells you whether any of the texts supports that claim.
The model loads on the first call (about 2 s) and stays loaded for the rest of the session.

### From another project

Your project keeps its own Python and packages (any Python 3.8 or newer: venv, conda, Jupyter).
`minicheck_local` is a single file that needs no packages. PyTorch and the model run in MiniCheck Local's own Python in the background, so nothing clashes with your project's dependencies.

Either add one line at the top of the script:

```python
import sys; sys.path.insert(0, "/path/to/minicheck-econ/python")
import minicheck_local as mc
```

or run this once with the project's environment activated. After that, `import minicheck_local as mc` works in every script of that project without the extra line:

```bash
echo /path/to/minicheck-econ/python > "$(python -c 'import site; print(site.getsitepackages()[0])')/minicheck-econ.pth"
```

pandas then comes from your project's environment, if it has it. Without pandas, `mc.score_csv("file.csv")` scores a CSV with the columns `claim` and `text`.

## R

```r
source("/path/to/minicheck-econ/r/minicheck_local.R")

east   <- "The East River connects Upper New York Bay with Long Island Sound and separates Manhattan from Brooklyn and Queens."
hudson <- "The Hudson River rises in the Adirondack Mountains and flows into New York Harbor, between Manhattan and New Jersey."
claims <- c("The East River separates Manhattan from Brooklyn.", "The Hudson River rises in the Adirondack Mountains.")

print(minicheck_score(claims[1], east))                  # one claim, one text   -> 0.930
print(minicheck_score(claims, east))                     # many claims, one text -> 0.930 0.011
print(minicheck_score(claims[1], c(east, hudson)))       # one claim, many texts -> 0.930 0.043
print(minicheck_score(claims, c(east, hudson)))          # pairs                 -> 0.930 0.934
print(minicheck_score_matrix(claims, c(east, hudson)))   # every claim with every text: 2 x 2 matrix

# a whole table (base R, no extra packages)
df <- read.csv("/path/to/minicheck-econ/examples/pairs.csv", fileEncoding = "UTF-8")
df$probability <- minicheck_score(df$claim, df$text)
print(df[, c("probability", "claim")])
```

This needs only base R, and it works the same from any folder, project or RStudio session: put the `source(...)` line at the top of the script.
Your project's R packages don't matter, because the model runs in MiniCheck Local's own Python in the background.
`apply(m, 1, max)` on the matrix tells you whether any of the texts supports each claim.
Each call loads the model once, so pass whole vectors instead of calling it in a loop. If either the claim or the text is `NA`, the result is `NA`.

## Command line

```bash
bin/minicheck score --claim "The East River separates Manhattan from Brooklyn." --text "The East River connects Upper New York Bay with Long Island Sound and separates Manhattan from Brooklyn and Queens."
bin/minicheck score --input examples/pairs.csv --output scored.csv   # adds a column "probability"
```

The CSV has to be UTF-8 with the columns `claim` and `text`. Comma, semicolon and tab separators are all detected. `bin/minicheck --help` lists everything else.

## Options

Python, R and the command line all take these two options:

| option | values |
|---|---|
| `model` | `flan-t5-large`, `bespoke-7b`, `bespoke-7b-8bit`, `deberta-v3-large`, `roberta-large`; see [Which model?](#which-model). Default: `flan-t5-large` if it is installed, otherwise the installed model. |
| `device` | `auto` (default: `mps` for the 7B models, `cpu` for the others), `cpu` or `mps` (the Mac's GPU). For the small models, `cpu` matches the official MiniCheck code exactly and `mps` is 2 to 3 times faster, with results that differ by about 0.000001. The 7B models are very slow on `cpu`. |

For example `mc.score(claims, texts, model="bespoke-7b")` in Python, `minicheck_score(claims, texts, model = "bespoke-7b")` in R, or `bin/minicheck score --model bespoke-7b ...`.
With the 7B models, pass all claims and texts in one call: texts that are scored against several claims are then read only once.

Speed on an M5 MacBook with `flan-t5-large` on `cpu`: 75 ms for a one-sentence text, 0.5 s for 400 words, 3 s for 1,800 words.

## What the number means

- It is the probability that **the text** supports the claim. It does not say whether the claim is true in the world. Above 0.5 counts as "supported".
- Give it **one sentence per claim**. Split a longer answer into sentences and score each one.
- Long texts are cut into chunks (about 500 words for `flan-t5-large`, about 32,000 tokens for the 7B models), and the best-matching chunk decides the score.
- The models were trained on **English**. Check them on your own data before relying on them for other languages.
- An empty text gives 0. With the small models on `cpu`, the same input always gives exactly the same number. On `mps`, the last digits can differ slightly depending on what else is scored in the same call.

## Moving the folder

You can move the folder anywhere. Afterwards, run `bash install.sh` again (it takes seconds and downloads nothing), and update the path in the `sys.path`, `.pth` and `source(...)` lines of your projects.

## Citation

If you use MiniCheck Local, please cite our paper:

```bibtex
@TechReport{dp-753,
  author   = {Bethmage, Eleftherios and Zahner, Johannes},
  astring  = {Eleftherios Bethmage, Johannes Zahner},
  title    = {Tracing the Spread of Inflation Narratives: The Transmission of FOMC Communication to Household Expectations via the Media},
  month    = {November},
  year     = {2026},
  pages    = {53},
  number   = {753},
  size     = {1741},
  language = {en},
  keywords = {Central Bank Communication, Household Expectations, Media Transmission, Narratives, Natural Language Processing, LLM},
  jelclass = {E58, C55, Z13, G50},
  abstract = {Households know little about central banking, yet research finds that they adjust their expectations around monetary policy announcements. We address this puzzle by showing that Federal Open Market Committee (FOMC) inflation narratives -- causal explanations for a rising inflation rate -- are transmitted to households via the media, thereby influencing how they form expectations. Using hand-annotated FOMC press conference transcripts, we evaluate large language models (LLMs) in their capability to identify inflation narratives. We then link these narratives to contemporaneous New York Times coverage and household expectation data to trace how FOMC communication shapes household expectations. Employing an event-study IV approach, we exploit shifts in FOMC narrative emphasis to instrument high-frequency variation in media coverage. Each additional FOMC inflation narrative raises household inflation expectations by about half a percentage point through the media channel. The effect is concentrated among households most likely to consume the New York Times.}
}
```

Please also cite MiniCheck, which this tool runs:

```bibtex
@inproceedings{tang-etal-2024-minicheck,
  title     = {MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents},
  author    = {Liyan Tang and Philippe Laban and Greg Durrett},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  year      = {2024},
  publisher = {Association for Computational Linguistics},
  url       = {https://arxiv.org/pdf/2404.10774}
}
```

## Credits and licenses

The code in this repository is under the Apache License 2.0 (`LICENSE`).
The scoring code in `engine/` is adapted from the official MiniCheck code (github.com/Liyan06/MiniCheck, commit b58b9fa), also Apache License 2.0; see `licenses/`. It gives identical results.
The small models' weights (`lytang/MiniCheck-*` on Hugging Face) are MIT-licensed. Bespoke-MiniCheck-7B (`bespokelabs/Bespoke-MiniCheck-7B`) is under CC BY-NC 4.0, which allows only non-commercial use; for commercial licensing, Bespoke Labs asks to be contacted. The 7B code in `engine/minicheck_engine/bespoke.py` is our own implementation of the model, written to give the same scores as the official MiniCheck code with vLLM; it does not run the model repository's code.
No model weights are part of this repository: the installer downloads them at fixed revisions.
The paper in `paper/` is © the authors and is not covered by the code license.
