"""The AudioSet class names PaSST predicts, and which of them a word names.

The regeneration axis reads the change in the classifier's 527 class
probabilities, and one of its readings needs to know which classes a removed
word refers to. Both helpers lived in a program that has been removed, so they
are here, where the programs that use them are.
"""

import csv
import os
import re
import urllib.request

from pa_t2a import paths

URL = ("https://raw.githubusercontent.com/qiuqiangkong/"
       "audioset_tagging_cnn/master/metadata/class_labels_indices.csv")


def audioset_labels() -> list[str]:
    """527 AudioSet class names, in PaSST's output order.

    Downloaded once and cached; the order is the classifier's, so it must come
    from the index column rather than the file's row order.
    """
    cache = os.path.join(paths.DATASETS, "artifacts", "audioset_labels.csv")
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        urllib.request.urlretrieve(URL, cache)
    with open(cache) as fh:
        rows = list(csv.DictReader(fh))
    return [r["display_name"] for r in sorted(rows, key=lambda r: int(r["index"]))]


def match_classes(word: str, labels: list[str]) -> list[int]:
    """The classes whose name contains `word` as a whole word.

    Whole-word matching, and a trailing `s` on either side, so that `dog` finds
    "Dog" and "Dogs" without `bark` also finding "Barkentine".
    """
    w = re.escape(word.lower().strip(".,;:'\"").rstrip("s"))
    pat = re.compile(rf"\b{w}s?\b")
    return [i for i, name in enumerate(labels) if pat.search(name.lower())]
