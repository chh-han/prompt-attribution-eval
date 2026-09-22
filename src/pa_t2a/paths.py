"""Where things are, resolved once.

Every program in this package used to re-derive the repository root and push
`src` onto `sys.path`; that was thirty copies of the same four lines, and it
only existed because the programs lived outside the package. They are inside it
now, so the root is computed here and the directories are named rather than
rebuilt from string fragments at each call site.
"""

from __future__ import annotations

import os

#: repository root: .../src/pa_t2a/paths.py -> .../
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA = os.path.join(ROOT, "data")
#: per-caption scores every table is built from
SCORES = os.path.join(DATA, "scores")
#: frozen table output, so a change of code cannot move a number unnoticed
BASELINE = os.path.join(DATA, "baseline")
#: caption text, fetched rather than shipped (see pa_t2a.utils.prepare.captions)
CAPTIONS = DATA
#: the authors' own implementations, the oracle for the equivalence checks
REFERENCE = os.path.join(ROOT, "reference")

#: not in the repository: corpora, targets, generated audio, explainer masks.
#: Overridable because they live wherever the person running this put them.
AUDIOGENX = os.environ.get("PA_T2A_AUDIOGENX", os.path.join(ROOT, "audiogenX"))
DATASETS = os.environ.get("PA_T2A_DATASETS", os.path.join(ROOT, "datasets"))


def corpus_csv(dataset: str) -> str:
    """The caption file `pa_t2a.utils.prepare.captions` writes."""
    return os.path.join(DATA, f"{dataset}.csv")


def manifest(dataset: str) -> str:
    return os.path.join(DATA, f"manifest_{dataset}.csv")
