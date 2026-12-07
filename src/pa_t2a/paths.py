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

#: A score set is one measurement against one set of target sequences, laid out
#: the same way every time:
#:
#:     <set>/scores   per-caption scores every table is built from
#:     <set>/targets  the fixed target sequences Z they were measured against
#:     <set>/masks    AudioGenX's explainer masks, one packed file per corpus
#:     <set>/tokens   the sequences Table 5 regenerated
#:
#: `paper` holds the paper's measurements (both corpora) and the Clotho analyses
#: added in the author response; `redraw` is the second, independent AudioCaps
#: draw. PA_T2A_SET selects one by name, or names any directory laid out the same.
SET = os.environ.get("PA_T2A_SET", "paper")
SET_DIR = (os.path.join(DATA, SET) if SET in ("paper", "redraw")
           else os.path.join(ROOT, SET))
SCORES = os.path.join(SET_DIR, "scores")
TARGETS = os.path.join(SET_DIR, "targets")
MASKS = os.path.join(SET_DIR, "masks")
TOKENS = os.path.join(SET_DIR, "tokens")
#: frozen table output, so a change of code cannot move a number unnoticed
BASELINE = os.path.join(DATA, "baseline")
#: caption text, fetched rather than shipped (see pa_t2a.utils.prepare.captions)
CAPTIONS = DATA
#: the authors' own implementations, the oracle for the equivalence checks
REFERENCE = os.path.join(ROOT, "reference")

#: not in the repository: corpora, targets, generated audio, explainer masks.
#: Overridable because they live wherever the person running this put them.
AUDIOGENX = os.environ.get("PA_T2A_AUDIOGENX", os.path.join(ROOT, "audiogenX"))
#: intermediate files of the GPU stages and downloaded artefacts; never committed
WORK = os.environ.get("PA_T2A_WORK", os.path.join(ROOT, "work"))


def corpus_csv(dataset: str) -> str:
    """The caption file `pa_t2a.utils.prepare.captions` writes."""
    return os.path.join(DATA, f"{dataset}.csv")


def manifest(dataset: str) -> str:
    return os.path.join(DATA, f"manifest_{dataset}.csv")


def packed_masks(dataset: str) -> str:
    """The AudioGenX masks of the score set in use: they depend on the target
    sequences, so every set carries its own."""
    return os.path.join(MASKS, f"{dataset}.npz")


def targets(dataset: str) -> str:
    """The target sequences of the score set in use."""
    return os.path.join(TARGETS, f"{dataset}_sequences.pt")
