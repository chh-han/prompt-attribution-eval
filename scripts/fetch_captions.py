"""Rebuild the caption files from the corpora upstream, because we do not ship them.

WHY THE CAPTIONS ARE NOT IN THIS REPOSITORY
-------------------------------------------
`content` and `ntok` are computed from the words of a caption, so the analysis
needs the text. It used to sit inside `results/scores/*.json`, which made the
repository a redistribution of 2,025 captions from two corpora whose terms are
neither MIT nor identical to each other: AudioCaps states academic use only, and
Clotho's caption CSVs are under a Tampere University licence that its own Zenodo
record describes as mainly non-commercial with attribution. So the text is gone
and this script puts it back from the source, under whatever terms you accept
there.

WHAT IS SHIPPED INSTEAD
-----------------------
`data/manifest_<corpus>.csv`: for each index, the key that identifies the row
upstream, and a truncated SHA-256 of the caption. The key is an identifier, not
the crowd-written text -- an integer `audiocap_id`, or the Freesound file name
Clotho is indexed by.

    index, audiocap_id | clotho_file, caption_sha256_16

THE INDEX IS NOT A ROW NUMBER UPSTREAM. Our order is not AudioCaps' order, so a
positional join would silently misalign every row and quietly corrupt the
`content` and `ntok` rows of a table. The join is on the key, and then EVERY
caption is checked against its hash. A single mismatch is fatal here rather than
a wrong number three stages later.

Clotho gives five captions per clip; this corpus is `caption_1` throughout,
which the hashes confirm.

One normalisation, and it is not cosmetic: the caption is stripped of
surrounding whitespace before use and before hashing, because the corpus CSVs
here were built that way. Exactly one upstream row differs by it -- Clotho's
`Metra Train.wav` carries a trailing space -- and without the strip that row
fails its hash and this script refuses to write anything. Leaving the strip out
so the mismatch "shows up honestly" would only mean the file never builds.

    uv run python scripts/fetch_captions.py                # both corpora
    uv run python scripts/fetch_captions.py --dataset test
"""

import argparse
import csv
import hashlib
import io
import os
import sys
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SOURCES = {
    "test": {
        "key": "audiocap_id",
        "url": "https://raw.githubusercontent.com/cdjkim/audiocaps/master/dataset/test.csv",
        "what": "AudioCaps test split (Kim et al., NAACL-HLT 2019)",
        "terms": "academic use only, per the upstream README",
    },
    "clotho": {
        "key": "clotho_file",
        "url": "https://zenodo.org/records/4783391/files/"
               "clotho_captions_evaluation.csv?download=1",
        "what": "Clotho evaluation split (Drossos et al., ICASSP 2020)",
        "terms": "Tampere University licence, mainly non-commercial with attribution",
    },
}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def upstream_rows(url: str) -> list[dict]:
    with urllib.request.urlopen(url, timeout=120) as fh:
        text = fh.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def build(ds: str, force: bool) -> int:
    src = SOURCES[ds]
    key = src["key"]
    out = os.path.join(REPO, "data", f"{ds}.csv")
    if os.path.exists(out) and not force:
        print(f"{ds}: data/{ds}.csv exists already (--force to rebuild)")
        return 0

    manifest = os.path.join(REPO, "data", f"manifest_{ds}.csv")
    want = list(csv.DictReader(open(manifest)))
    print(f"{ds}: {len(want)} captions from {src['what']}")
    print(f"  terms: {src['terms']}")

    rows = upstream_rows(src["url"])
    # `.strip()` is the normalisation the corpus CSVs were built with; see the
    # module docstring for the one row that depends on it.
    if ds == "clotho":
        # five captions per clip; this corpus is caption_1 throughout
        table = {r["file_name"]: r["caption_1"].strip() for r in rows}
    else:
        table = {r["audiocap_id"]: r["caption"].strip() for r in rows}
    print(f"  upstream: {len(table)} rows")

    missing, wrong, built = [], [], []
    for rec in want:
        k = rec[key]
        if k not in table:
            missing.append(k)
            continue
        cap = table[k]
        if sha(cap) != rec["caption_sha256_16"]:
            wrong.append(k)
            continue
        built.append({"index": int(rec["index"]), key: k, "caption": cap})

    if missing or wrong:
        # Refuse to write a partial file: a table computed on a silently short
        # or silently shifted corpus is worse than no table.
        print(f"\n  FAILED: {len(missing)} keys not found upstream, "
              f"{len(wrong)} captions did not match their hash")
        for k in (missing + wrong)[:5]:
            print(f"    {k}")
        print("  the upstream file may have changed; nothing was written")
        return 1

    def write(path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["index", key, "caption"])
            w.writeheader()
            w.writerows(built)

    write(out)
    print(f"  all {len(built)} hashes verified -> data/{ds}.csv")

    # The GPU stages read the corpus from the AudioGenX tree rather than from
    # `data/`, so fetching the captions and stopping here would leave those
    # stages failing on a missing file for no visible reason. Mirror it when
    # that tree is present; say so when it is not, instead of guessing.
    agx = os.environ.get("PA_TTA_AUDIOGENX", os.path.join(REPO, "audiogenX"))
    if os.path.isdir(agx):
        mirror = os.path.join(agx, "data", ds, f"{ds}.csv")
        if os.path.exists(mirror) and not force:
            print(f"  {mirror} exists already, left alone")
        else:
            write(mirror)
            print(f"  mirrored -> {mirror} (the GPU stages read it there)")
    else:
        print(f"  note: {agx} not present, so the GPU stages' copy was not written;\n"
              f"        they read <PA_TTA_AUDIOGENX>/data/{ds}/{ds}.csv")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, choices=sorted(SOURCES))
    ap.add_argument("--force", action="store_true", help="rebuild an existing file")
    args = ap.parse_args()
    todo = [args.dataset] if args.dataset else sorted(SOURCES)
    rc = 0
    for ds in todo:
        rc |= build(ds, args.force)
        print()
    if rc == 0:
        print("The captions are yours under the terms above, not under this "
              "repository's MIT licence.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
