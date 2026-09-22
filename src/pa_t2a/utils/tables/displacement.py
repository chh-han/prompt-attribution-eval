"""Table 1: displacement of the remaining embeddings.

Reads what `pa_t2a.exp.groundtruth.embedding_displacement` measured and prints
the two medians the paper reports. The relative displacement is the median of
the per-word ratio, not the ratio of the two medians -- those differ, and the
second is what a reader would get by dividing the rows above.

    python -m pa_t2a.utils.tables.displacement
"""

import argparse
import glob
import json
import os

import numpy as np

from pa_t2a import paths
from pa_t2a.corpus import CORPORA


def read(dataset: str):
    hits = glob.glob(os.path.join(paths.SCORES, f"displacement_{dataset}_*.json"))
    if not hits:
        raise FileNotFoundError(
            f"no displacement_{dataset}_*.json in {paths.SCORES}; measure it with\n"
            "    python -m pa_t2a.exp.groundtruth.embedding_displacement "
            f"--dataset {dataset} --out ...")
    d = json.load(open(sorted(hits)[0]))
    dist = np.concatenate([np.asarray(r["dist"]) for row in d["rows"]
                           for r in row["per_removal"] if r["dist"]])
    norm = np.concatenate([np.asarray(r["nrm"]) for row in d["rows"]
                           for r in row["per_removal"] if r["nrm"]])
    return d, dist, norm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(sorted(CORPORA)))
    args = ap.parse_args()
    names = args.datasets.split(",")
    cols = {n: read(n) for n in names}

    print("Displacement of the remaining embeddings when a prompt is encoded "
          "again\nwith one word removed from the string.\n")
    head = "".join(f"{n:>14}" for n in names)
    print(f"  {'':<34}{head}")
    print(f"  {'No. of captions':<34}"
          + "".join(f"{CORPORA[n][1]:>14}" for n in names))
    print(f"  {'Median Euclidean distance':<34}"
          + "".join(f"{np.median(cols[n][1]):>14.3f}" for n in names))
    print(f"  {'Median relative displacement':<34}"
          + "".join(f"{100 * np.median(cols[n][1] / cols[n][2]):>13.1f}%"
                    for n in names))
    retok = {n: sum(r["n_retokenised"] for row in cols[n][0]["rows"]
                    for r in row["per_removal"]) for n in names}
    print(f"\n  Surviving words whose token count changed: "
          + ", ".join(f"{n} {retok[n]}" for n in names) + ".")
    print("  Under Eq. (1) the distance is exactly zero: the embeddings of the "
          "words\n  that stay are the ones computed from the original prompt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
